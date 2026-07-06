import os
# 【解决 OpenMP 冲突报错】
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
TOTAL_EPOCHS = 400
BATCH_SIZE = 128
LATENT_DIM = 10          # 噪声维度
EMBED_DIM = 4            # 材料类别嵌入维度
NUM_MATERIALS = 5        # 材料种类总数 (0~4)

LEARNING_RATE_G = 1e-3
LEARNING_RATE_D = 2e-4
LAMBDA_PHYSICS = 2.0     # 物理约束损失权重系数
OUTPUT_DIR = 'GeneratedData'
MODEL_OUTPUT_DIR = 'SavedModels'

PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
LABEL_FEATURE = 'Vr'

# =====================================================================
# 2. 核心通用物理模型 (Physical Equations)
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

    coeffs = {
        '22SiMn2TiB': [1006.4354, 0.7594, 0.57954, -0.13900, 0.94092],
        'Q345E':      [1043.1937, 0.74948, 0.60382, -0.16073, 0.96081],
        'Q235A':      [1078.9612, 0.87047, 0.63779, -0.09968, 0.77184],
        '2A12':       [1026.2234, 0.76218, 0.58868, -0.12750, 0.89527],
        '2pi_Armor':  [1053.2306, 1.16890, 0.61260, 5.47e-05, 0.95967]
    }
    
    a = coeffs.get(material_name, coeffs['Q235A'])
    term_mat = ((rho_t / rho_p)**a[2]) * ((sig_st / sig_sp)**a[3])
    v50 = a[0] * (h_d_ratio**a[1]) * term_mat * (sec_theta**a[4])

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
        id_to_name = {
            0: '22SiMn2TiB',
            1: 'Q345E',
            2: 'Q235A',
            3: '2A12',
            4: '2pi_Armor'
        }
        material_name = id_to_name.get(int(material_idx), 'Q235A')
        
        _, Vr = calculate_xie_zhangjian_universal(
            diameter=d, h=h, theta_deg=theta, Vi=Vi, 
            material_name=material_name, rho_t=rho_t, sig_st=Y_t, 
            rho_p=rho_p, sig_sp=Y_p
        )
    except Exception:
        Vr = 0.0
    return Vr


def compute_theoretical_vr_batch(phys_cond_tensor, material_idxs, preprocessor):
    """
    在GPU训练中快速反归一化并计算理论残余速度，为生成器提供直观的目标导向约束
    """
    device = phys_cond_tensor.device
    cond_np = phys_cond_tensor.detach().cpu().numpy()
    mat_ids = material_idxs.detach().cpu().numpy()
    
    # 还原真实物理参数
    real_features = np.zeros_like(cond_np)
    for i, fname in enumerate(PHYSICAL_FEATURES):
        min_val = preprocessor.min_values[fname]
        max_val = preprocessor.max_values[fname]
        real_features[:, i] = cond_np[:, i] * (max_val - min_val) + min_val

    theoretical_vrs = []
    for i in range(len(cond_np)):
        v_theory = call_specific_physics_model(int(mat_ids[i]), *real_features[i])
        theoretical_vrs.append(v_theory)

    return torch.tensor(theoretical_vrs, dtype=torch.float32, device=device).view(-1, 1)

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

    def transform(self, df, feature_cols=PHYSICAL_FEATURES):
        normalized = []
        for col in feature_cols:
            val = pd.to_numeric(df[col], errors='coerce').fillna(self.median_values[col]).values
            denom = self.max_values[col] - self.min_values[col]
            norm_col = (val - self.min_values[col]) / denom if denom != 0 else np.zeros_like(val)
            normalized.append(norm_col)
        return torch.FloatTensor(np.column_stack(normalized))


class PenetrationDataset(Dataset):
    def __init__(self, features, labels, material_idxs):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels).view(-1, 1)
        self.material_idxs = torch.LongTensor(material_idxs)
        
    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.material_idxs[idx]


def generate_dataset_file(num_per_material=500):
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

    print(f"正在生成基础数据集 (共 {len(materials) * num_per_material} 条)...")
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
    file_path = os.path.join(OUTPUT_DIR, 'ballistic_dataset.csv')
    df.to_csv(file_path, index=False, encoding='utf-8-sig')
    return df


def load_and_normalize(dataset_path):
    df = pd.read_csv(dataset_path, encoding='utf-8-sig').sample(frac=1, random_state=SEED).reset_index(drop=True)
    preprocessor = DataPreprocessor()
    preprocessor.fit(df, PHYSICAL_FEATURES, LABEL_FEATURE)

    feat_tensor = preprocessor.transform(df)
    label_values = pd.to_numeric(df[LABEL_FEATURE], errors='coerce').fillna(preprocessor.median_values[LABEL_FEATURE]).values
    label_tensor = torch.tensor(label_values, dtype=torch.float).view(-1, 1)
    meta_values = pd.to_numeric(df['material_id'], errors='coerce').fillna(0).astype(int).values
    meta_tensor = torch.tensor(meta_values, dtype=torch.long)

    return feat_tensor, label_tensor, meta_tensor, preprocessor

# =====================================================================
# 4. 神经网络结构 (Simple CGAN with Material Embedding)
# =====================================================================
class Generator(nn.Module):
    def __init__(self, latent_dim, physical_dim, embed_dim, num_materials, hidden_dims=[128, 256], output_scale=3000):
        super(Generator, self).__init__()
        self.output_scale = output_scale
        self.material_embedding = nn.Embedding(num_materials, embed_dim)
        
        layers = []
        input_dim = latent_dim + physical_dim + embed_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Softplus())  # 确保速度非负
        self.model = nn.Sequential(*layers)

    def forward(self, noise, physical_condition, material_idx):
        mat_feat = self.material_embedding(material_idx)
        x = torch.cat([noise, physical_condition, mat_feat], dim=1)
        return self.model(x) * self.output_scale


class Discriminator(nn.Module):
    def __init__(self, physical_dim, embed_dim, num_materials, hidden_dims=[256, 128]):
        super(Discriminator, self).__init__()
        self.material_embedding = nn.Embedding(num_materials, embed_dim)
        
        layers = []
        input_dim = physical_dim + 1 + embed_dim  # 工况(8) + 残余速度(1) + 材料嵌入(4)
        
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

    def forward(self, physical_condition, label, material_idx):
        mat_feat = self.material_embedding(material_idx)
        if label.dim() == 1:
            label = label.unsqueeze(1)
        x = torch.cat([physical_condition, label, mat_feat], dim=1)
        return self.model(x)

# =====================================================================
# 5. 训练引擎与推理生成 (Training & Generation)
# =====================================================================
def train_pi_cgan(feat_t, lab_t, meta_t, preprocessor):
    device = torch.device(DEVICE)
    dataset = PenetrationDataset(feat_t, lab_t, meta_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    G = Generator(LATENT_DIM, len(PHYSICAL_FEATURES), EMBED_DIM, NUM_MATERIALS).to(device)
    D = Discriminator(len(PHYSICAL_FEATURES), EMBED_DIM, NUM_MATERIALS).to(device)

    optimizer_G = optim.Adam(G.parameters(), lr=LEARNING_RATE_G, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=LEARNING_RATE_D, betas=(0.5, 0.999))
    
    criterion_gan = nn.BCELoss()
    criterion_physics = nn.L1Loss()  # 采用 L1 损失计算真实值与生成速度的绝对偏差

    print("=" * 50 + "\n开始标准 PI-CGAN 物理协同训练...\n" + "=" * 50)
    for epoch in range(1, TOTAL_EPOCHS + 1):
        d_losses, g_losses, physics_losses = [], [], []

        for real_phys_cond, real_vr, m_idx in loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond = real_phys_cond.to(device)
            real_vr = real_vr.to(device)
            m_idx = m_idx.to(device)

            real_label = torch.FloatTensor(batch_sz, 1).uniform_(0.9, 1.0).to(device)
            fake_label = torch.FloatTensor(batch_sz, 1).uniform_(0.0, 0.1).to(device)

            # ---------------------
            # 1. 训练判别器 D
            # ---------------------
            optimizer_D.zero_grad()
            
            # 真实样本对评分
            d_real_out = D(real_phys_cond, real_vr, m_idx)
            # 生成样本对评分
            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            fake_vr = G(noise, real_phys_cond, m_idx)
            d_fake_out = D(real_phys_cond, fake_vr.detach(), m_idx)
            
            d_loss = criterion_gan(d_real_out, real_label) + criterion_gan(d_fake_out, fake_label)
            d_loss.backward()
            optimizer_D.step()

            # ---------------------
            # 2. 训练生成器 G
            # ---------------------
            optimizer_G.zero_grad()
            
            # 对抗损失：G 试图让 D 将假样本误判为真
            d_fake_out_for_g = D(real_phys_cond, fake_vr, m_idx)
            g_adv_loss = criterion_gan(d_fake_out_for_g, real_label)
            
            # 物理损失：计算生成 Vr 与 理论物理计算 Vr 之间的绝对值误差
            # 归一化缩放（除以最大理论值3000）使物理损失和对抗损失在相似的数量级
            vr_theoretical = compute_theoretical_vr_batch(real_phys_cond, m_idx, preprocessor)
            g_phys_loss = criterion_physics(fake_vr / 3000.0, vr_theoretical / 3000.0)
            
            # 协同损失总和
            g_loss = g_adv_loss + LAMBDA_PHYSICS * g_phys_loss
            g_loss.backward()
            optimizer_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            physics_losses.append(g_phys_loss.item() * 3000.0)  # 换算回真实单位以便观测

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{TOTAL_EPOCHS}] | D Loss: {np.mean(d_losses):.4f} | "
                  f"G Loss: {np.mean(g_losses):.4f} | Physics L1 Error: {np.mean(physics_losses):.2f} m/s")

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'pi_cgan_g.pth'))
    return G


def generate_data(G, num_samples, preprocessor, raw_df, target_material_idx=2):
    print("=" * 50 + f"\n正在为材料 {target_material_idx} 生成 {num_samples} 条仿真数据...\n" + "=" * 50)
    device = torch.device(DEVICE)
    G.eval()

    sampled_conditions = raw_df[PHYSICAL_FEATURES].sample(n=num_samples, replace=True, random_state=SEED).values
    normalized_conditions = np.zeros_like(sampled_conditions)
    for i, fname in enumerate(PHYSICAL_FEATURES):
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
    df_result = pd.DataFrame(generated_data, columns=PHYSICAL_FEATURES + ['Vr'])
    df_result['material_id'] = target_material_idx

    output_path = os.path.join(OUTPUT_DIR, f'cgan_gen_material_{target_material_idx}.csv')
    df_result.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"新生成的仿真数据已保存至: {output_path}")
    return df_result

# =====================================================================
# 6. 验证与画图 (Validation & Plotting)
# =====================================================================
def plot_real_vs_predicted(real_values, predicted_values, title="Real vs. Predicted Residual Velocity (Vr)", save_path="comparison.png"):
    real_values = np.array(real_values).flatten()
    predicted_values = np.array(predicted_values).flatten()
    
    plt.figure(figsize=(6, 5), dpi=120)
    plt.scatter(real_values, predicted_values, alpha=0.5, color='#1f77b4', edgecolors='k', s=20, label='Data Points')
    
    min_val = min(real_values.min(), predicted_values.min())
    max_val = max(real_values.max(), predicted_values.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='#d62728', linestyle='--', linewidth=2, label='Perfect Fit (y=x)')
    
    plt.xlabel('Real Velocity (m/s)', fontsize=10)
    plt.ylabel('Predicted Velocity (m/s)', fontsize=10)
    plt.title(title, fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=9)
    plt.tight_layout()
    
    plt.savefig(save_path)
    print(f"对比散点图已存至: {save_path}")
    try:
        plt.show()
    except Exception:
        pass


def evaluate_and_plot(G, test_loader, preprocessor, device):
    G.eval()
    all_reals, all_preds = [], []
    check_done = False

    with torch.no_grad():
        for real_phys_cond, real_vr, m_idx in test_loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond = real_phys_cond.to(device)
            m_idx = m_idx.to(device)

            if not check_done:
                cond_np = real_phys_cond.cpu().numpy()
                real_features = np.zeros_like(cond_np)
                for i, fname in enumerate(PHYSICAL_FEATURES):
                    min_val = preprocessor.min_values[fname]
                    max_val = preprocessor.max_values[fname]
                    real_features[:, i] = cond_np[:, i] * (max_val - min_val) + min_val

                labels_np = real_vr.cpu().numpy().flatten()
                m_ids_np = m_idx.cpu().numpy().flatten()
                
                print("\n" + "="*30 + " 随机物理校验采样 " + "="*30)
                for idx in range(min(5, batch_sz)):
                    mat_id = int(m_ids_np[idx])
                    label_vr_val = labels_np[idx]
                    theory_vr_val = call_specific_physics_model(mat_id, *real_features[idx])
                    print(f"样本 {idx+1} | 材料ID: {mat_id} | 理论 Vr: {theory_vr_val:8.2f} m/s | 标签 Vr: {label_vr_val:8.2f} m/s")
                print("="*78 + "\n")
                check_done = True

            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            pred_vr = G(noise, real_phys_cond, m_idx)
            
            all_reals.extend(real_vr.cpu().numpy().flatten())
            all_preds.extend(pred_vr.cpu().numpy().flatten())
            
            if len(all_reals) >= 1000:
                break
                
    plot_real_vs_predicted(all_reals, all_preds, title="PI-CGAN: Real vs Generated Vr")

# =====================================================================
# 7. 主程序运行入口 (Main Pipeline)
# =====================================================================
if __name__ == "__main__":
    # Step 1: 物理计算公式测试
    test_vr = call_specific_physics_model(2, 0.008, 0.0082, 680.0, 7850.0, 1516.5 * 1e6, 17700.0, 1100.0 * 1e6, 20.0)
    print(f"物理校核：张健公式理论输出残余速度 (Q235A): {test_vr:.2f} m/s")

    # Step 2: 采样数据生成与加载
    raw_df = generate_dataset_file(1000)
    dataset_file = os.path.join(OUTPUT_DIR, 'ballistic_dataset.csv')
    feat_tensor, label_tensor, meta_tensor, preprocessor = load_and_normalize(dataset_file)

    # Step 3: 标准 PI-CGAN 训练
    G = train_pi_cgan(feat_tensor, label_tensor, meta_tensor, preprocessor)

    # Step 4: 评估与散点图验证
    test_dataset = PenetrationDataset(feat_tensor, label_tensor, meta_tensor)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)
    evaluate_and_plot(G, test_loader, preprocessor, DEVICE)

    # Step 5: 应用生成器生成新数据
    generate_data(G, 500, preprocessor, raw_df, target_material_idx=2)
    print("\n训练与推理流程已执行完毕。")