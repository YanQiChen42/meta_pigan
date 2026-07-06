import os
# 【第一步：必须放在最顶端，解决 OpenMP 冲突报错】
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

# =====================================================================
# 1. 参数配置 (Configuration)
# =====================================================================
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
WARMUP_EPOCHS = 300
TOTAL_EPOCHS = 800
BATCH_SIZE = 128
LATENT_DIM = 1
META_DIM = 1             # 材料ID映射为4维连续向量
NUM_MATERIALS = 5        # 材料种类总数 (0~4)

LEARNING_RATE_G = 1e-3
LEARNING_RATE_D = 1e-4
KAPPA_PHYSICS = 0.1      # 物理一致性评分核宽度系数
OUTPUT_DIR = 'GeneratedData'
MODEL_OUTPUT_DIR = 'SavedModels'

META_PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
LABEL_FEATURE = 'Vr'

# =====================================================================
# 2. 核心通用物理模型集成 (Integrated Physical Equations)
# =====================================================================
def calculate_xie_zhangjian_universal(diameter, h, theta_deg, Vi, material_name, 
                                     rho_t, sig_st, rho_p=17700.0, sig_sp=955e6):
    """
    基于张健公式的通用生成函数
    """
    d = max(float(diameter), 1e-7)
    h_val = float(h)
    theta_rad = np.radians(theta_deg)
    
    cos_val = np.cos(theta_rad)
    sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
    h_d_ratio = h_val / d

    # 映射材料系数 (基于回归拟合结果)
    coeffs = {
        '22SiMn2TiB': [1006.4354, 0.7594, 0.57954, -0.13900, 0.94092],
        'Q345E':      [1043.1937, 0.74948, 0.60382, -0.16073, 0.96081],
        'Q235A':      [1078.9612, 0.87047, 0.63779, -0.09968, 0.77184],
        '2A12':       [1026.2234, 0.76218, 0.58868, -0.12750, 0.89527],
        '2pi_Armor':  [1053.2306, 1.16890, 0.61260, 5.47e-05, 0.95967]
    }
    
    a = coeffs.get(material_name, coeffs['Q235A'])
    
    # 计算 V50
    term_mat = ((rho_t / rho_p)**a[2]) * ((sig_st / sig_sp)**a[3])
    v50 = a[0] * (h_d_ratio**a[1]) * term_mat * (sec_theta**a[4])

    # 计算残余速度 Vr
    m_p = (np.pi * d**3 / 6.0) * rho_p
    m_plug = (np.pi * d**2 / 4.0) * (h_val * sec_theta) * rho_t
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        Vr = mass_ratio * np.sqrt(np.maximum(Vi**2 - v50**2, 0.0))
    else:
        Vr = 0.0

    return float(v50), float(Vr)


def call_specific_physics_model(material_idx, d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta):
    """
    根据材料ID检索特定物理公式
    """
    try:
        # 建立 ID 到材料名称的映射
        id_to_name = {
            0: '22SiMn2TiB',
            1: 'Q345E',
            2: 'Q235A',
            3: '2A12',
            4: '2pi_Armor'
        }
        material_name = id_to_name.get(int(material_idx), 'Q235A')
        
        _, Vr = calculate_xie_zhangjian_universal(
            diameter=d, 
            h=h, 
            theta_deg=theta, 
            Vi=Vi, 
            material_name=material_name, 
            rho_t=rho_t, 
            sig_st=Y_t, 
            rho_p=rho_p, 
            sig_sp=Y_p
        )
    except Exception as e:
        print(f"Physics Error: {e}")
        Vr = 0.0
    return Vr


def compute_physics_consistency_meta(data_tensor, label_vr, material_idxs, preprocessor, kappa=KAPPA_PHYSICS):
    """计算 Meta 版物理一致性评分"""
    device = data_tensor.device
    batch_size = data_tensor.shape[0]
    
    # 1. 反归一化
    data_np = data_tensor.detach().cpu().numpy()
    real_features = np.zeros_like(data_np)
    for i, fname in enumerate(META_PHYSICAL_FEATURES):
        min_val = preprocessor.min_values[fname]
        max_val = preprocessor.max_values[fname]
        real_features[:, i] = data_np[:, i] * (max_val - min_val) + min_val

    vr_generated = label_vr.detach().cpu().numpy().squeeze()
    if vr_generated.ndim == 0: 
        vr_generated = np.array([vr_generated])

    material_ids = material_idxs.detach().cpu().numpy()
    physics_scores = []
    for i in range(batch_size):
        params = real_features[i]
        mat_id = int(material_ids[i])
        
        # 修正：根据当前批次内每条数据样本对应的实际材料 ID 进行理论公式调用
        vr_theoretical = call_specific_physics_model(mat_id, *params)
        
        # 计算相对误差
        if vr_theoretical < 1e-3 and vr_generated[i] < 1e-1:
            rel_error = 0.0
        else:
            rel_error = np.abs(vr_generated[i] - vr_theoretical) / (np.abs(vr_theoretical) + 10.0)
        
        score = np.exp(-0.5 * (rel_error / kappa)**2)
        physics_scores.append(score)

    return torch.tensor(physics_scores, dtype=torch.float32, device=device).view(-1, 1)

# =====================================================================
# 3. 数据集与预处理器 (Dataset & Pipeline)
# =====================================================================
class DataPreprocessor:
    def __init__(self):
        self.min_values = {}
        self.max_values = {}
        self.median_values = {}

    def fit(self, df, feature_cols, label_col):
        for col in feature_cols + [label_col]:
            valid_series = pd.to_numeric(df[col], errors='coerce')
            self.min_values[col] = float(valid_series.min())
            self.max_values[col] = float(valid_series.max())
            self.median_values[col] = float(valid_series.median())

    def transform(self, df, feature_cols=META_PHYSICAL_FEATURES):
        normalized = []
        for col in feature_cols:
            val = pd.to_numeric(df[col], errors='coerce').fillna(self.median_values[col]).values
            denom = self.max_values[col] - self.min_values[col]
            norm_col = (val - self.min_values[col]) / denom if denom != 0 else np.zeros_like(val)
            normalized.append(norm_col)
        return torch.FloatTensor(np.column_stack(normalized))


class MetaPenetrationDataset(Dataset):
    def __init__(self, features, labels, material_idxs):
        self.features = torch.FloatTensor(features) if not isinstance(features, torch.Tensor) else features
        self.labels = torch.FloatTensor(labels).view(-1, 1) if not isinstance(labels, torch.Tensor) else labels
        self.material_idxs = torch.LongTensor(material_idxs) if not isinstance(material_idxs, torch.Tensor) else material_idxs
        
    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.material_idxs[idx]


def generate_dataset_file(num_per_material=500):
    """
    运行您提供的自动化数据生成逻辑，保存多材料物理仿真基础数据集
    """
    rng = np.random.default_rng(SEED)
    materials = [
        ('22SiMn2TiB', 7780.0, 1540.9e6, 0),
        ('Q345E',      7850.0, 518.0e6,  1),
        ('Q235A',      7850.0, 451.7e6,  2),
        ('2A12',       2785.0, 465.0e6,  3),
        ('2pi_Armor',  7850.0, 1650.0e6, 4)
    ]
    data_rows = []
    rho_p = 17700.0
    sig_sp = 955e6

    print(f"正在生成基础多材料数据集 (共 {len(materials) * num_per_material} 条)...")
    for mat_name, rt, st, mid in materials:
        for _ in range(num_per_material):
            d = rng.uniform(0.005, 0.012)
            h = rng.uniform(0.002, 0.020)
            theta = rng.uniform(0, 60.0)
            vi = rng.uniform(400.0, 1800.0)

            _, vr = calculate_xie_zhangjian_universal(d, h, theta, vi, mat_name, rt, st, rho_p, sig_sp)
            data_rows.append({
                'd': d, 'h': h, 'Vi': vi, 'theta': theta,
                'material_name': mat_name, 'material_id': mid,
                'rho_t': rt, 'Y_t': st, 'rho_p': rho_p, 'Y_p': sig_sp, 'Vr': vr
            })

    df = pd.DataFrame(data_rows)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_path = os.path.join(OUTPUT_DIR, 'multi_material_ballistic_dataset.csv')
    df.to_csv(file_path, index=False, encoding='utf-8-sig')
    print(f"数据生成完成！保存至: {file_path}")
    return df


def load_dual_datasets_and_normalize(dataset_path):
    """加载仿真合成数据和实验数据，并将其打包成 Tensor 元组"""
    print("=" * 50 + "\nLoading Meta-Datasets...\n" + "=" * 50)
    
    # 统一读取生成的 CSV 文件
    df_phys = pd.read_csv(dataset_path, encoding='utf-8-sig')
    df_real = pd.read_csv(dataset_path, encoding='utf-8-sig')

    feat_cols = META_PHYSICAL_FEATURES 
    label_col = LABEL_FEATURE
    meta_col = 'material_id'

    df_all = pd.concat([df_phys, df_real], axis=0)
    preprocessor = DataPreprocessor()
    preprocessor.fit(df_all, feat_cols, label_col)

    def create_bundle(df):
        feat_tensor = preprocessor.transform(df)
        label_values = pd.to_numeric(df[label_col], errors='coerce').fillna(preprocessor.median_values[label_col]).astype(float).values
        label_tensor = torch.tensor(label_values, dtype=torch.float).view(-1, 1)
        meta_values = pd.to_numeric(df[meta_col], errors='coerce').fillna(0).astype(int).values
        meta_tensor = torch.tensor(meta_values, dtype=torch.long)
        return (feat_tensor, label_tensor, meta_tensor)

    df_combined = pd.concat([df_phys, df_real], axis=0).sample(frac=1).reset_index(drop=True)
    combined_bundle = create_bundle(df_combined)
    real_bundle = create_bundle(df_real)

    return combined_bundle, real_bundle, preprocessor

# =====================================================================
# 4. 神经网络结构 (Generator & Discriminator with Meta Embedding)
# =====================================================================
class Generator(nn.Module):
    def __init__(self, latent_dim, Physical_dim, Meta_Dim, num_materials, hidden_dims, output_scale=3000):
        super(Generator, self).__init__()
        self.output_scale = output_scale
        self.material_embedding = nn.Embedding(num_materials, Meta_Dim)
        
        layers = []
        input_dim = latent_dim + Physical_dim + Meta_Dim  # 10 + 8 + 4 = 22
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3)
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Softplus()) 
        self.model = nn.Sequential(*layers)

    def forward(self, noise, physical_condition, material_idx):
        meta_feat = self.material_embedding(material_idx) 
        x = torch.cat([noise, physical_condition, meta_feat], dim=1) 
        return self.model(x) * self.output_scale


class Discriminator(nn.Module):
    def __init__(self, Physical_dim, Meta_Dim, num_materials, hidden_dims):
        super(Discriminator, self).__init__()
        self.material_embedding = nn.Embedding(num_materials, Meta_Dim)
        
        layers = []
        input_dim = Physical_dim + 1 + 1 + Meta_Dim  # 8 + 1 + 1 + 4 = 14
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim), 
                nn.LeakyReLU(0.2), 
                nn.Dropout(0.3)
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Sigmoid()) 
        self.model = nn.Sequential(*layers)

    def forward(self, physical_condition, label, physics_score, material_idx):
        meta_feat = self.material_embedding(material_idx) 
        if label.dim() == 1:
            label = label.unsqueeze(1)
        if physics_score.dim() == 1:
            physics_score = physics_score.unsqueeze(1)
            
        x = torch.cat([physical_condition, label, physics_score, meta_feat], dim=1)
        return self.model(x)

# =====================================================================
# 5. 双阶段训练引擎与推理数据生成 (Training & Generation)
# =====================================================================
def train_meta_pigan(combined_bundle, real_data_bundle, preprocessor):
    device = torch.device(DEVICE)

    # 1. 准备两阶段 DataLoader
    feat_c, lab_c, meta_c = combined_bundle
    dataset_combined = MetaPenetrationDataset(feat_c, lab_c, meta_c)
    loader_combined = DataLoader(dataset_combined, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    feat_r, lab_r, meta_r = real_data_bundle
    dataset_real = MetaPenetrationDataset(feat_r, lab_r, meta_r)
    loader_real = DataLoader(dataset_real, batch_size=min(len(feat_r), BATCH_SIZE), shuffle=True)

    G = Generator(LATENT_DIM, 8, META_DIM, NUM_MATERIALS, [64, 128, 256]).to(device)
    D = Discriminator(8, META_DIM, NUM_MATERIALS, [256, 128, 64]).to(device)

    # 3. 优化器
    optimizer_G = optim.Adam(G.parameters(), lr=LEARNING_RATE_G, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=LEARNING_RATE_D, betas=(0.5, 0.999))
    scheduler_G = optim.lr_scheduler.StepLR(optimizer_G, step_size=2000, gamma=0.8)
    scheduler_D = optim.lr_scheduler.StepLR(optimizer_D, step_size=2000, gamma=0.9)
    criterion = nn.BCELoss()

    target_mean = torch.tensor(lab_r.mean(), device=device)
    target_std = torch.tensor(lab_r.std(), device=device)

    print("=" * 50 + "\n开始双阶段模型物理协同训练...\n" + "=" * 50)
    for epoch in range(1, TOTAL_EPOCHS + 1):
        if epoch <= WARMUP_EPOCHS:
            current_loader = loader_combined
            stage_tag = "Warm-up"
        else:
            current_loader = loader_real
            stage_tag = "Fine-tune"

        d_losses, g_losses, avg_fake_physics = [], [], []

        for real_phys_cond, real_vr, m_idx in current_loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond = real_phys_cond.to(device)
            real_vr = real_vr.to(device)
            m_idx = m_idx.to(device)

            real_label_smooth = torch.FloatTensor(batch_sz, 1).uniform_(0.9, 1.0).to(device)
            fake_label_smooth = torch.FloatTensor(batch_sz, 1).uniform_(0.0, 0.1).to(device)

            # 真实物理约束评估
            real_physics_scores = compute_physics_consistency_meta(real_phys_cond, real_vr, m_idx, preprocessor)

            # 生成器生成数据
            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            fake_vr = G(noise, real_phys_cond, m_idx)

            # 生成物理约束评估
            fake_physics_scores = compute_physics_consistency_meta(real_phys_cond, fake_vr, m_idx, preprocessor)

            # 训练判别器 D
            optimizer_D.zero_grad()
            d_real_out = D(real_phys_cond, real_vr, real_physics_scores, m_idx)
            d_fake_out = D(real_phys_cond, fake_vr.detach(), fake_physics_scores.detach(), m_idx)
            
            d_loss = criterion(d_real_out, real_label_smooth) + criterion(d_fake_out, fake_label_smooth)
            d_loss.backward()
            optimizer_D.step()

            # 训练生成器 G
            optimizer_G.zero_grad()
            d_fake_output_for_g = D(real_phys_cond, fake_vr, fake_physics_scores, m_idx)
            
            g_adv_loss = criterion(d_fake_output_for_g, real_label_smooth) 
            g_dist_loss = torch.abs(fake_vr.mean() - target_mean) + torch.abs(fake_vr.std() - target_std)
            g_physics_reward_loss = torch.mean(1.0 - fake_physics_scores)
            
            g_loss = 7 * g_adv_loss + 0.0 * g_dist_loss + 1.0 * g_physics_reward_loss
            g_loss.backward()
            optimizer_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            avg_fake_physics.append(fake_physics_scores.mean().item())

        scheduler_G.step()
        scheduler_D.step()

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{TOTAL_EPOCHS}] Stage: {stage_tag} | D Loss: {np.mean(d_losses):.4f} | "
                  f"G Loss: {np.mean(g_losses):.4f} | Eta_fake: {np.mean(avg_fake_physics):.3f}")

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pigan_g.pth'))
    torch.save(D.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pigan_d.pth'))
    return G, D


def generate_data(G, num_samples, preprocessor, raw_df, target_material_idx=2):
    print("=" * 50 + f"\nGenerating {num_samples} samples...\n" + "=" * 50)
    device = torch.device(DEVICE)
    G.eval()

    # 直接使用生成数据中的特征段作为工况采样源
    sampled_conditions = raw_df[META_PHYSICAL_FEATURES].sample(n=num_samples, replace=True, random_state=SEED).values
    normalized_conditions = np.zeros_like(sampled_conditions)
    for i, fname in enumerate(META_PHYSICAL_FEATURES):
        min_val, max_val = preprocessor.min_values[fname], preprocessor.max_values[fname]
        normalized_conditions[:, i] = (sampled_conditions[:, i] - min_val) / (max_val - min_val)

    generated_data = []
    with torch.no_grad():
        for i in range(0, num_samples, BATCH_SIZE):
            batch_conditions = torch.FloatTensor(normalized_conditions[i:i + BATCH_SIZE]).to(device)
            noise = torch.randn(batch_conditions.size(0), LATENT_DIM, device=device)
            m_idx = torch.full((batch_conditions.size(0),), target_material_idx, dtype=torch.long).to(device)
            fake_labels = G(noise, batch_conditions, m_idx).cpu().numpy()
            batch_data = np.hstack([sampled_conditions[i:i + batch_conditions.size(0)], fake_labels])
            generated_data.append(batch_data)

    generated_data = np.vstack(generated_data)
    df_result = pd.DataFrame(generated_data, columns=META_PHYSICAL_FEATURES + ['Vr'])
    df_result['material_id'] = target_material_idx

    output_path = os.path.join(OUTPUT_DIR, f'meta_gen_material_{target_material_idx}.csv')
    df_result.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"Generated data saved to: {output_path}")
    return df_result

# 5.5 模型预测评估与可视化绘图 (Evaluation & Plotting)
# =====================================================================
def plot_real_vs_predicted(real_values, predicted_values, title="Real vs. Predicted Residual Velocity (Vr)", save_path="comparison.png"):
    """
    绘制真实值与预测值的散点对比图
    """
    real_values = np.array(real_values).flatten()
    predicted_values = np.array(predicted_values).flatten()
    
    plt.figure(figsize=(7, 6), dpi=120)
    
    # 绘制散点
    plt.scatter(real_values, predicted_values, alpha=0.5, color='#1f77b4', edgecolors='k', s=25, label='Data Points')
    
    # 绘制 y = x 完美预测参考线
    min_val = min(real_values.min(), predicted_values.min())
    max_val = max(real_values.max(), predicted_values.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='#d62728', linestyle='--', linewidth=2, label='Perfect Fit (y=x)')
    
    plt.xlabel('Real Velocity (m/s)', fontsize=11)
    plt.ylabel('Predicted Velocity (m/s)', fontsize=11)
    plt.title(title, fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    
    plt.xlim(min_val - 50, max_val + 50)
    plt.ylim(min_val - 50, max_val + 50)
    plt.tight_layout()
    
    # 保存至本地，防止在无GUI界面环境（如服务器上）运行时报错崩溃
    plt.savefig(save_path)
    print(f"散点对比图已成功保存至: {save_path}")
    
    try:
        plt.show()
    except Exception as e:
        print(f"当前环境不支持图形窗口弹窗展示，已跳过 plt.show(): {e}")


def evaluate_and_plot(G, test_loader, preprocessor, device):
    """
    在测试/验证集上运行预测并绘图
    """
    G.eval()
    all_reals = []
    all_preds = []
    print("\n" + "="*30 + " 物理公式预测值 vs 数据标签校验 " + "="*30)
    check_done = False

    with torch.no_grad():
        for real_phys_cond, real_vr, m_idx in test_loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond = real_phys_cond.to(device)
            m_idx = m_idx.to(device)
             # ==================== 【此处为新增的物理校验打印代码】 ====================
            if not check_done:
                # 反归一化工况参数
                cond_np = real_phys_cond.cpu().numpy()
                real_features = np.zeros_like(cond_np)
                for i, fname in enumerate(META_PHYSICAL_FEATURES):
                    min_val = preprocessor.min_values[fname]
                    max_val = preprocessor.max_values[fname]
                    real_features[:, i] = cond_np[:, i] * (max_val - min_val) + min_val

                labels_np = real_vr.cpu().numpy().flatten()
                m_ids_np = m_idx.cpu().numpy().flatten()
                
                # 打印前 5 个样本的校验结果
                num_checks = min(5, batch_sz)
                for idx in range(num_checks):
                    params = real_features[idx]
                    mat_id = int(m_ids_np[idx])
                    label_vr_val = labels_np[idx]
                    
                    # 使用底层公式计算理论值
                    theory_vr_val = call_specific_physics_model(mat_id, *params)
                    abs_error = abs(theory_vr_val - label_vr_val)
                    
                    print(f"样本 {idx+1} | 材料ID: {mat_id} | 物理公式理论 Vr: {theory_vr_val:8.3f} m/s | 数据集标签 Vr: {label_vr_val:8.3f} m/s | 绝对误差: {abs_error:.5f}")
                print("="*92 + "\n")
                check_done = True
            # =====================================================================
            # 使用标准的 LATENT_DIM 产生随机噪声
            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            pred_vr = G(noise, real_phys_cond, m_idx)
            
            all_reals.extend(real_vr.cpu().numpy().flatten())
            all_preds.extend(pred_vr.cpu().numpy().flatten())
            
            if len(all_reals) >= 1000:  # 限制绘制前 1000 个样本，防止图像过于拥挤
                break
                
    plot_real_vs_predicted(all_reals, all_preds, title="Meta-PIGAN: Real vs Predicted Vr")


# =====================================================================
# 6. 主程序运行入口 (Main Pipeline)
# =====================================================================
if __name__ == "__main__":
    # 模拟通用测试公式
    d_test, h_test, Vi_test, theta_test = 0.008, 0.0082, 680.0, 20.0
    rho_t_steel, Y_t_steel = 7850.0, 1516.5 * 1e6
    rho_p_93w, Y_p_93w = 17700.0, 1100.0 * 1e6

    test_vr = call_specific_physics_model(
        material_idx=2,  # ID 2 指向 Q235A
        d=d_test, h=h_test, Vi=Vi_test, 
        rho_t=rho_t_steel, Y_t=Y_t_steel, 
        rho_p=rho_p_93w, Y_p=Y_p_93w, theta=theta_test
    )
    print(f"测试校验：张健公式输出残余速度 (Q235A): {test_vr:.3f} m/s")

    # Step 1: 生成基础多材料训练数据集并保存
    print("\nStep 1: 生成训练数据集")
    raw_df = generate_dataset_file(1000)
    dataset_file = os.path.join(OUTPUT_DIR, 'multi_material_ballistic_dataset.csv')

    # Step 2: 加载并进行归一化归集
    combined_bundle, real_bundle, preprocessor = load_dual_datasets_and_normalize(dataset_file)

    # Step 3: Meta-PIGAN 双阶段协同训练
    print("\nStep 2: 启动 Meta-PIGAN 训练")
    G, D = train_meta_pigan(combined_bundle, real_bundle, preprocessor)

    # Step 3.5: 评估预测并绘制真实值与预测值对比散点图
    print("\nStep 3: 评估模型并绘制真实值 vs 预测值散点对比图")
    test_dataset = MetaPenetrationDataset(combined_bundle[0], combined_bundle[1], combined_bundle[2])
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)
    evaluate_and_plot(G, test_loader, preprocessor, DEVICE)

    # Step 4: 应用生成器生成仿真实验数据
    print("\nStep 4: 使用生成器生成指定材料类型的仿真数据")
    generate_data(G, 500, preprocessor, raw_df, target_material_idx=2)
    print("\n所有任务已顺利执行完毕！")