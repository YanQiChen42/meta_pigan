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
import pickle
from sklearn.model_selection import train_test_split
# =====================================================================
# 1. 参数配置 (Configuration)
# =====================================================================
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
TOTAL_EPOCHS = 4000
BATCH_SIZE = 1024*6
LATENT_DIM = 10          # 噪声维度
META_EMBED_DIM = 4       # 元特征映射后的连续向量维度
NUM_MATERIALS = 5        # 材料种类总数 (0~4)

LEARNING_RATE_G = 1e-3
LEARNING_RATE_D = 4e-4
LAMBDA_PHYSICS = 2.0     # 物理约束损失权重系数
OUTPUT_DIR = 'GeneratedData'
MODEL_OUTPUT_DIR = 'SavedModels//cpu50000'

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
    device = phys_cond_tensor.device
    cond_np = phys_cond_tensor.detach().cpu().numpy()
    mat_ids = material_idxs.detach().cpu().numpy()
    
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


def generate_dataset_file(num_per_material=500000):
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
# 4. 神经网络结构 (Meta PI-CGAN)
# =====================================================================
class MetaEmbeddingLearner(nn.Module):
    """
    轻量级元表征生成器 (Meta-Learner): 
    通过提取材料物理属性(rho_t, Y_t)，动态输出连续的Meta表征向量，
    用于辅助生成器和判别器感知不同材料间的物理差异。
    """
    def __init__(self, embed_dim=4):
        super(MetaEmbeddingLearner, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, embed_dim)
        )
        
    def forward(self, physical_condition):
        # 提取第3项(rho_t)与第4项(Y_t)作为材料自身的物理元特征
        meta_features = physical_condition[:, 3:5]
        return self.net(meta_features)


class Generator(nn.Module):
    def __init__(self, latent_dim, physical_dim, meta_dim, hidden_dims=[128, 256], output_scale=3000):
        super(Generator, self).__init__()
        self.output_scale = output_scale
        self.meta_learner = MetaEmbeddingLearner(embed_dim=meta_dim)
        
        layers = []
        input_dim = latent_dim + physical_dim + meta_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Softplus())
        self.model = nn.Sequential(*layers)

    def forward(self, noise, physical_condition):
        meta_feat = self.meta_learner(physical_condition)
        x = torch.cat([noise, physical_condition, meta_feat], dim=1)
        return self.model(x) * self.output_scale


class Discriminator(nn.Module):
    def __init__(self, physical_dim, meta_dim, hidden_dims=[256, 128]):
        super(Discriminator, self).__init__()
        self.meta_learner = MetaEmbeddingLearner(embed_dim=meta_dim)
        
        layers = []
        input_dim = physical_dim + 1 + meta_dim
        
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

    def forward(self, physical_condition, label):
        meta_feat = self.meta_learner(physical_condition)
        if label.dim() == 1:
            label = label.unsqueeze(1)
        x = torch.cat([physical_condition, label, meta_feat], dim=1)
        return self.model(x)

# =====================================================================
# 5. 训练与数据生成 (Training & Generation)
# =====================================================================
def train_meta_pi_cgan(feat_t, lab_t, meta_t, preprocessor):
    device = torch.device(DEVICE)
    dataset = PenetrationDataset(feat_t, lab_t, meta_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    G = Generator(LATENT_DIM, len(PHYSICAL_FEATURES), META_EMBED_DIM).to(device)
    D = Discriminator(len(PHYSICAL_FEATURES), META_EMBED_DIM).to(device)

    optimizer_G = optim.Adam(G.parameters(), lr=LEARNING_RATE_G, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=LEARNING_RATE_D, betas=(0.5, 0.999))
    
    criterion_gan = nn.BCELoss()
    criterion_physics = nn.L1Loss()

    history = []  # 【修复】：在这里初始化 history 列表

    print("=" * 50 + "\n开始 Meta PI-CGAN 协同训练...\n" + "=" * 50)
    for epoch in range(1, TOTAL_EPOCHS + 1):
        d_losses, g_losses, physics_losses, g_adv_losses = [], [], [], []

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
            
            d_real_out = D(real_phys_cond, real_vr)
            
            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            fake_vr = G(noise, real_phys_cond)
            d_fake_out = D(real_phys_cond, fake_vr.detach())
            
            d_loss = criterion_gan(d_real_out, real_label) + criterion_gan(d_fake_out, fake_label)
            d_loss.backward()
            optimizer_D.step()

            # ---------------------
            # 2. 训练生成器 G (包含元物理约束)
            # ---------------------
            optimizer_G.zero_grad()
            
            d_fake_out_for_g = D(real_phys_cond, fake_vr)
            g_adv_loss = criterion_gan(d_fake_out_for_g, real_label)
            
            # 元物理计算目标约束
            vr_theoretical = compute_theoretical_vr_batch(real_phys_cond, m_idx, preprocessor)
            g_phys_loss = criterion_physics(fake_vr / 3000.0, vr_theoretical / 3000.0)
            
            g_loss = g_adv_loss + LAMBDA_PHYSICS * g_phys_loss
            g_loss.backward()
            optimizer_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            physics_losses.append(g_phys_loss.item() * 3000.0)
            g_adv_losses.append(g_adv_loss.item())

        # 【修复】：移到单个 epoch 迭代结束处，且转换数值为浮点数，避免保存 Tensor 对象导致内存无法释放
        history.append({
            'epoch': epoch,
            'd_loss': float(np.mean(d_losses)),
            'g_loss': float(np.mean(g_losses)),
            'g_adv_loss': float(np.mean(g_adv_losses)),
            'physics_err': float(np.mean(physics_losses))
        })

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{TOTAL_EPOCHS}] | D Loss: {np.mean(d_losses):.4f} | "
                  f"G Loss: {np.mean(g_losses):.4f} | Physics Meta Error: {np.mean(physics_losses):.2f} m/s")

    # 训练结束后保存为 csv 文件
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    df_history = pd.DataFrame(history)
    df_history.to_csv(os.path.join(MODEL_OUTPUT_DIR, 'training_history.csv'), index=False)
    
    torch.save(G.state_dict(), 
               os.path.join(MODEL_OUTPUT_DIR, 'meta_pi_cgan_g.pth'))
    torch.save(D.state_dict(),
               os.path.join(MODEL_OUTPUT_DIR, 'meta_pi_cgan_d.pth'))
    with open(os.path.join(MODEL_OUTPUT_DIR, 'preprocessor.pkl'), 'wb') as f:
        pickle.dump(preprocessor, f)
    return G


def generate_data(G, num_samples, preprocessor, raw_df, target_material_idx=2):
    print("=" * 50 + f"\n元特征动态生成: 材料ID {target_material_idx} 的新数据样本...\n" + "=" * 50)
    device = torch.device(DEVICE)
    G.eval()

    sampled_conditions = raw_df[PHYSICAL_FEATURES].sample(n=num_samples, replace=True, random_state=SEED).values
    
    # 强制将采样到的工况对齐为指定的靶板材料属性 (此处以材料 ID 2 的属性做替换)
    target_meta_data = raw_df[raw_df['material_id'] == target_material_idx].iloc[0]
    # 替换其中的物理属性：rho_t (索引3), Y_t (索引4)
    sampled_conditions[:, 3] = target_meta_data['rho_t']
    sampled_conditions[:, 4] = target_meta_data['Y_t']

    # normalized_conditions = np.zeros_like(sampled_conditions)
    # for i, fname in enumerate(PHYSICAL_FEATURES):
    #     min_val, max_val = preprocessor.min_values[fname], preprocessor.max_values[fname]
    #     normalized_conditions[:, i] = (sampled_conditions[:, i] - min_val) / (max_val - min_val)
# 使用安全的预处理器进行转换，规避除以零导致的 NaN
    df_temp = pd.DataFrame(sampled_conditions, columns=PHYSICAL_FEATURES)
    normalized_conditions = preprocessor.transform(df_temp).numpy()

    generated_data = []
    with torch.no_grad():
        for i in range(0, num_samples, BATCH_SIZE):
            batch_conditions = torch.FloatTensor(normalized_conditions[i:i + BATCH_SIZE]).to(device)
            noise = torch.randn(batch_conditions.size(0), LATENT_DIM, device=device)
            
            fake_labels = G(noise, batch_conditions).cpu().numpy()
            batch_data = np.hstack([sampled_conditions[i:i + batch_conditions.size(0)], fake_labels])
            generated_data.append(batch_data)

    generated_data = np.vstack(generated_data)
    df_result = pd.DataFrame(generated_data, columns=PHYSICAL_FEATURES + ['Vr'])
    df_result['material_id'] = target_material_idx

    output_path = os.path.join(OUTPUT_DIR, f'meta_cgan_gen_{target_material_idx}.csv')
    df_result.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"生成的仿真数据已保存至: {output_path}")
    return df_result

# =====================================================================
# 6. 验证与画图 (Validation & Plotting) - 已修改支持不同材料不同形状
# =====================================================================
# def plot_real_vs_predicted(real_values, predicted_values, material_ids, 
#                            title="Real vs. Predicted Residual Velocity (Vr)", save_path="comparison.png"):
#     """
#     绘制真实值与预测值的散点对比图，不同材料使用不同的颜色和形状(Marker)标识
#     """
#     real_values = np.array(real_values).flatten()
#     predicted_values = np.array(predicted_values).flatten()
#     material_ids = np.array(material_ids).flatten()
    
#     # 定义不同材料ID对应的名称、颜色和形状
#     mat_meta = {
#         0: {'name': '22SiMn2TiB', 'color': '#d62728', 'marker': 'o'},  # 红色圆形
#         1: {'name': 'Q345E',      'color': '#1f77b4', 'marker': 's'},  # 蓝色方形
#         2: {'name': 'Q235A',      'color': '#2ca02c', 'marker': '^'},  # 绿色上三角
#         3: {'name': '2A12',       'color': '#ff7f0e', 'marker': 'D'},  # 橙色菱形
#         4: {'name': '2pi_Armor',  'color': '#9467bd', 'marker': 'v'}   # 紫色下三角
#     }
    
#     plt.figure(figsize=(7, 6), dpi=120)
    
#     # 遍历不同的材料类别分别绘制散点
#     unique_ids = np.unique(material_ids)
#     for mat_id in unique_ids:
#         mask = (material_ids == mat_id)
#         meta = mat_meta.get(int(mat_id), {'name': f'Unknown_{mat_id}', 'color': 'gray', 'marker': 'x'})
        
#         plt.scatter(
#             real_values[mask], 
#             predicted_values[mask], 
#             alpha=0.6, 
#             color=meta['color'], 
#             marker=meta['marker'], 
#             edgecolors='k', 
#             linewidths=0.5,
#             s=30, 
#             label=meta['name']
#         )
    
#     # 绘制 y = x 完美预测参考线
#     min_val = min(real_values.min(), predicted_values.min())
#     max_val = max(real_values.max(), predicted_values.max())
#     plt.plot([min_val, max_val], [min_val, max_val], color='#555555', linestyle='--', linewidth=2, label='Perfect Fit (y=x)')
    
#     plt.xlabel('Real Velocity (m/s)', fontsize=11)
#     plt.ylabel('Predicted Velocity (m/s)', fontsize=11)
#     plt.title(title, fontsize=12)
#     plt.grid(True, linestyle=':', alpha=0.6)
#     plt.legend(fontsize=9, loc='upper left')
#     plt.tight_layout()
    
#     plt.savefig(save_path)
#     print(f"对比散点图已成功保存至: {save_path}")
#     try:
#         plt.show()
#     except Exception:
#         pass
def plot_real_vs_predicted(real_values, predicted_values, material_ids, 
                           title="Real vs. Predicted Residual Velocity ($V_r$)", 
                           save_path="parity_plot_with_bounds.png"):
    """
    绘制符合学术出版标准的 Parity Plot，带 ±10% 误差边界
    """
    real_values = np.array(real_values).flatten()
    predicted_values = np.array(predicted_values).flatten()
    material_ids = np.array(material_ids).flatten()
    
    # 学术期刊常用配色与标记
    mat_meta = {
        0: {'name': '22SiMn2TiB', 'color': '#D32F2F', 'marker': 'o'},  
        1: {'name': 'Q345E',      'color': '#1976D2', 'marker': 's'},  
        2: {'name': 'Q235A',      'color': '#388E3C', 'marker': '^'},  
        3: {'name': '2A12',       'color': '#F57C00', 'marker': 'D'},  
        4: {'name': '2pi_Armor',  'color': '#7B1FA2', 'marker': 'v'}   
    }
    
    # 调谐 matplotlib 学术排版微调
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    
    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=300)
    
    # 绘制各材料散点
    unique_ids = np.unique(material_ids)
    for mat_id in unique_ids:
        mask = (material_ids == mat_id)
        meta = mat_meta.get(int(mat_id), {'name': f'Unknown_{mat_id}', 'color': 'gray', 'marker': 'x'})
        ax.scatter(
            real_values[mask], 
            predicted_values[mask], 
            alpha=0.7, 
            color=meta['color'], 
            marker=meta['marker'], 
            edgecolors='#333333', 
            linewidths=0.6,
            s=35, 
            label=meta['name'],
            zorder=3
        )
    
    # 绘制 y = x 完美预测参考线
    min_val = min(real_values.min(), predicted_values.min(), 10.0)
    max_val = max(real_values.max(), predicted_values.max())
    lims = [0, max_val * 1.05]
    
    ax.plot(lims, lims, color='#333333', linestyle='-', linewidth=1.2, label='Perfect Fit ($y=x$)', zorder=1)
    
    # 绘制 ±10% 误差边界虚线
    ax.plot(lims, [l * 1.10 for l in lims], color='#78909C', linestyle='--', linewidth=1.0, label=r'$\pm$10% Error Bound', zorder=2)
    ax.plot(lims, [l * 0.90 for l in lims], color='#78909C', linestyle='--', linewidth=1.0, zorder=2)
    
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Analytical Physical Solution $V_r$ (m/s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Generated CGAN Output $V_r$ (m/s)', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=12, pad=12)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(fontsize=9, loc='upper left', frameon=True, facecolor='white', edgecolor='#e0e0e0')
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"等值散点对比图已成功保存至: {save_path}")
    try:
        plt.show()
    except Exception:
        pass

def plot_error_distribution_with_cdf(real_values, predicted_values, save_path="error_distribution_cdf.png"):
    # """
    # 绘制相对误差分布直方图，融合 PDF 核密度估计曲线和 CDF 累积分布双轴图 (对标 Song 2024 论文规范)
    # """
    real_vals = np.array(real_values).flatten()
    pred_vals = np.array(predicted_values).flatten()
    
    # 计算相对误差 (避免分母为0)
    eps = 1e-5
    relative_errors = []
    for r, p in zip(real_vals, pred_vals):
        if np.abs(r) < 1.0:
            err = (p - r) / (r + eps)
        else:
            err = (p - r) / r
        relative_errors.append(err * 100.0) # 转换为百分比
        
    relative_errors = np.array(relative_errors)
    # 限制误差在 [-20%, 20%] 以内展示，避免异常值拉长坐标轴
    relative_errors = np.clip(relative_errors, -25.0, 25.0)

    fig, ax1 = plt.subplots(figsize=(6.5, 5), dpi=300)
    
    # 绘制左轴：误差频数分布直方图
    n, bins, patches = ax1.hist(relative_errors, bins=40, density=True, alpha=0.5, 
                                color='#0288D1', edgecolor='white', linewidth=0.5, label='Error Histogram')
    
    # 绘制左轴：核密度估计 (PDF) 拟合
    from scipy.stats import gaussian_kde
    try:
        kde = gaussian_kde(relative_errors)
        x_eval = np.linspace(-25, 25, 200)
        ax1.plot(x_eval, kde(x_eval), color='#01579B', linewidth=1.8, label='Fitted PDF')
    except Exception:
        pass
        
    ax1.set_xlabel('Relative Error (%)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Probability Density', fontsize=11, color='#01579B', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#01579B')
    ax1.set_xlim([-25, 25])
    ax1.grid(True, linestyle=':', alpha=0.5)

    # 创建右轴：绘制累积分布函数 (CDF)
    ax2 = ax1.twinx()
    sorted_errs = np.sort(relative_errors)
    cdf = np.arange(1, len(sorted_errs) + 1) / len(sorted_errs)
    ax2.plot(sorted_errs, cdf, color='#E64A19', linestyle='-.', linewidth=1.8, label='Cumulative Distribution (CDF)')
    ax2.set_ylabel('Cumulative Probability', fontsize=11, color='#E64A19', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#E64A19')
    ax2.set_ylim([0, 1.05])

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9, frameon=True)
    
    plt.title("Error Distribution and Cumulative Probability Profile", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"双轴误差分布与累计概率图已保存至: {save_path}")
    try:
        plt.show()
    except Exception:
        pass


# def plot_ballistic_curve_comparison(G, preprocessor, target_material_idx=2, save_path="ballistic_limit_curve.png"):
#     """
#     固定其他几何参数，绘制特定材料下的 Vi - Vr 经典物理弹道极限曲线与 CGAN 预测散点的对比图 (安全归一化版本)
#     """
#     device = torch.device(DEVICE)
#     G.eval()
    
#     materials_db = {
#         0: ('22SiMn2TiB', 7780.0, 1540.9e6),
#         1: ('Q345E',      7850.0, 518.0e6),
#         2: ('Q235A',      7850.0, 451.7e6),
#         3: ('2A12',       2785.0, 465.0e6),
#         4: ('2pi_Armor',  7850.0, 1650.0e6)
#     }
    
#     mat_name, rt, st = materials_db[target_material_idx]
#     vi_range = np.linspace(200.0, 1800.0, 200)
    
#     # 1. 产生真实的解析物理曲线
#     theoretical_vrs = []
#     for vi in vi_range:
#         _, vr = calculate_xie_zhangjian_universal(0.008, 0.008, 0.0, vi, mat_name, rt, st)
#         theoretical_vrs.append(vr)
        
#     # 2. 产生待预测工况矩阵
#     conditions_matrix = np.zeros((200, len(PHYSICAL_FEATURES)))
#     conditions_matrix[:, 0] = 0.008  # d
#     conditions_matrix[:, 1] = 0.008  # h
#     conditions_matrix[:, 2] = vi_range # Vi
#     conditions_matrix[:, 3] = rt     # rho_t
#     conditions_matrix[:, 4] = st     # Y_t
#     conditions_matrix[:, 5] = 17700.0# rho_p
#     conditions_matrix[:, 6] = 955e6  # Y_p
#     conditions_matrix[:, 7] = 0.0    # theta
    
#     # 【核心修复】：转换为 DataFrame 并利用预处理器进行安全归一化，防止分母为 0 产生 NaN
#     df_temp = pd.DataFrame(conditions_matrix, columns=PHYSICAL_FEATURES)
#     normalized_conditions = preprocessor.transform(df_temp)
        
#     with torch.no_grad():
#         batch_conditions = normalized_conditions.to(device)
#         noise = torch.randn(batch_conditions.size(0), LATENT_DIM, device=device)
#         predicted_vrs = G(noise, batch_conditions).cpu().numpy().flatten()
        
#     # 绘图
#     plt.figure(figsize=(6, 5), dpi=300)
#     plt.plot(vi_range, theoretical_vrs, color='#E53935', linestyle='-', linewidth=2, label='Analytical Physics Curve', zorder=2)
#     plt.scatter(vi_range, predicted_vrs, color='#1E88E5', marker='o', alpha=0.6, s=15, label='CGAN Generated Data', zorder=1)
    
#     plt.xlabel('Incident Velocity $V_i$ (m/s)', fontsize=11, fontweight='bold')
#     plt.ylabel('Residual Velocity $V_r$ (m/s)', fontsize=11, fontweight='bold')
#     plt.title(f"Ballistic Performance Curve comparison ({mat_name})", fontsize=12, pad=12)
#     plt.grid(True, linestyle=':', alpha=0.5)
#     plt.legend(fontsize=9, loc='upper left')
#     plt.tight_layout()
#     plt.savefig(save_path, bbox_inches='tight')
#     print(f"弹道极限性能对比曲线图已保存至: {save_path}")
#     try:
#         plt.show()
#     except Exception:
#         pass
def plot_ballistic_curve_comparison(G, preprocessor, target_material_idxs=[0, 1, 2, 3, 4], save_path="ballistic_limit_curve_multi.png"):
    """
    固定其他几何参数，在同一张图内绘制多个材料下的 Vi - Vr 经典物理弹道极限曲线与 CGAN 预测散点的对比图 (多材料安全归一化版本)
    """
    device = torch.device(DEVICE)
    G.eval()
    
    # 学术期刊规范：为每种材料配置统一的物理参数、主色调与散点标记
    materials_db = {
        0: ('22SiMn2TiB', 7780.0, 1540.9e6, '#D32F2F', 'o'),  
        1: ('Q345E',      7850.0, 518.0e6,  '#1976D2', 's'),  
        2: ('Q235A',      7850.0, 451.7e6,  '#388E3C', '^'),  
        3: ('2A12',       2785.0, 465.0e6,  '#F57C00', 'D'),  
        4: ('2pi_Armor',  7850.0, 1650.0e6, '#7B1FA2', 'v')   
    }
    
    vi_range = np.linspace(200.0, 1800.0, 200)
    
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    
    # 循环遍历并绘制选定的每种材料
    for idx in target_material_idxs:
        if idx not in materials_db:
            continue
        mat_name, rt, st, color, marker = materials_db[idx]
        
        # 1. 产生真实的解析物理曲线
        theoretical_vrs = []
        for vi in vi_range:
            _, vr = calculate_xie_zhangjian_universal(0.008, 0.008, 0.0, vi, mat_name, rt, st)
            theoretical_vrs.append(vr)
            
        # 2. 产生待预测工况矩阵
        conditions_matrix = np.zeros((200, len(PHYSICAL_FEATURES)))
        conditions_matrix[:, 0] = 0.008  # d
        conditions_matrix[:, 1] = 0.008  # h
        conditions_matrix[:, 2] = vi_range # Vi
        conditions_matrix[:, 3] = rt     # rho_t
        conditions_matrix[:, 4] = st     # Y_t
        conditions_matrix[:, 5] = 17700.0# rho_p
        conditions_matrix[:, 6] = 955e6  # Y_p
        conditions_matrix[:, 7] = 0.0    # theta
        
        # 安全归一化，规避除以零导致的 NaN
        df_temp = pd.DataFrame(conditions_matrix, columns=PHYSICAL_FEATURES)
        normalized_conditions = preprocessor.transform(df_temp)
            
        with torch.no_grad():
            batch_conditions = normalized_conditions.to(device)
            noise = torch.randn(batch_conditions.size(0), LATENT_DIM, device=device)
            predicted_vrs = G(noise, batch_conditions).cpu().numpy().flatten()
            
        # 绘制理论物理曲线（实线）
        ax.plot(vi_range, theoretical_vrs, color=color, linestyle='-', linewidth=1.5, 
                label=f'{mat_name} (Analytical)', zorder=2)
        # 绘制 CGAN 预测散点（轻微半透明，避免多层重叠遮挡）
        ax.scatter(vi_range, predicted_vrs, color=color, marker=marker, alpha=0.5, s=12, 
                   edgecolors='none', label=f'{mat_name} (CGAN)', zorder=1)
        
    ax.set_xlabel('Incident Velocity $V_i$ (m/s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Residual Velocity $V_r$ (m/s)', fontsize=11, fontweight='bold')
    ax.set_title("Multi-Material Ballistic Limit Curves Comparison", fontsize=12, pad=12)
    ax.grid(True, linestyle=':', alpha=0.5)
    
    # 采用双列图例，使整体布局更加紧凑整齐
    ax.legend(fontsize=8, loc='upper left', frameon=True, facecolor='white', edgecolor='#e0e0e0', ncol=2)
    plt.tight_layout()
    
    plt.savefig(save_path, bbox_inches='tight')
    print(f"多材料弹道极限对比图已成功保存至: {save_path}")
    try:
        plt.show()
    except Exception:
        pass

# def evaluate_and_plot(G, test_loader, preprocessor, device):
#     G.eval()
#     all_reals, all_preds, all_m_idxs = [], [], []
#     check_done = False

#     with torch.no_grad():
#         for real_phys_cond, real_vr, m_idx in test_loader:
#             batch_sz = real_phys_cond.size(0)
#             real_phys_cond = real_phys_cond.to(device)

#             if not check_done:
#                 cond_np = real_phys_cond.cpu().numpy()
#                 real_features = np.zeros_like(cond_np)
#                 for i, fname in enumerate(PHYSICAL_FEATURES):
#                     min_val = preprocessor.min_values[fname]
#                     max_val = preprocessor.max_values[fname]
#                     real_features[:, i] = cond_np[:, i] * (max_val - min_val) + min_val

#                 labels_np = real_vr.cpu().numpy().flatten()
#                 m_ids_np = m_idx.numpy().flatten()
                
#                 print("\n" + "="*30 + " 动态 Meta 采样物性验证 " + "="*30)
#                 for idx in range(min(5, batch_sz)):
#                     mat_id = int(m_ids_np[idx])
#                     label_vr_val = labels_np[idx]
#                     theory_vr_val = call_specific_physics_model(mat_id, *real_features[idx])
#                     print(f"样本 {idx+1} | 材料ID: {mat_id} | 理论物理解 Vr: {theory_vr_val:8.2f} m/s | 数据集标签 Vr: {label_vr_val:8.2f} m/s")
#                 print("="*78 + "\n")
#                 check_done = True

#             noise = torch.randn(batch_sz, LATENT_DIM, device=device)
#             pred_vr = G(noise, real_phys_cond)
            
#             all_reals.extend(real_vr.cpu().numpy().flatten())
#             all_preds.extend(pred_vr.cpu().numpy().flatten())
#             all_m_idxs.extend(m_idx.cpu().numpy().flatten())  # 收集当前批次的材料ID
            
#             if len(all_reals) >= 1000:
#                 break
                
#     plot_real_vs_predicted(all_reals, all_preds, all_m_idxs, title="Meta PI-CGAN: Real vs Generated Vr")
def evaluate_and_plot(G, test_loader, preprocessor, device):
    G.eval()
    all_reals, all_preds, all_m_idxs = [], [], []
    check_done = False

    with torch.no_grad():
        for real_phys_cond, real_vr, m_idx in test_loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond = real_phys_cond.to(device)

            if not check_done:
                cond_np = real_phys_cond.cpu().numpy()
                real_features = np.zeros_like(cond_np)
                for i, fname in enumerate(PHYSICAL_FEATURES):
                    min_val = preprocessor.min_values[fname]
                    max_val = preprocessor.max_values[fname]
                    real_features[:, i] = cond_np[:, i] * (max_val - min_val) + min_val

                labels_np = real_vr.cpu().numpy().flatten()
                m_ids_np = m_idx.numpy().flatten()
                
                print("\n" + "="*30 + " 动态 Meta 采样物性验证 " + "="*30)
                for idx in range(min(5, batch_sz)):
                    mat_id = int(m_ids_np[idx])
                    label_vr_val = labels_np[idx]
                    theory_vr_val = call_specific_physics_model(mat_id, *real_features[idx])
                    print(f"样本 {idx+1} | 材料ID: {mat_id} | 理论物理解 Vr: {theory_vr_val:8.2f} m/s | 数据集标签 Vr: {label_vr_val:8.2f} m/s")
                print("="*78 + "\n")
                check_done = True

            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            pred_vr = G(noise, real_phys_cond)
            
            all_reals.extend(real_vr.cpu().numpy().flatten())
            all_preds.extend(pred_vr.cpu().numpy().flatten())
            all_m_idxs.extend(m_idx.cpu().numpy().flatten())
            
            if len(all_reals) >= 1000:
                break
                
    # 1. 绘制带有±10%物理误差带的对比散点图
    plot_real_vs_predicted(all_reals, all_preds, all_m_idxs, title="Meta PI-CGAN: Real vs Generated $V_r$")
    
    # 2. 绘制相对误差双轴图 (PDF + CDF) (新增)
    plot_error_distribution_with_cdf(all_reals, all_preds)
    
    # 3. 绘制经典 Vi-Vr 极限对比曲线 (新增)
    plot_ballistic_curve_comparison(G, preprocessor, target_material_idxs=[0, 2, 3])
# =====================================================================
# 7. 主程序运行入口 (Main Pipeline)
# =====================================================================
if __name__ == "__main__":
    # Step 1: 物理计算公式测试
    test_vr = call_specific_physics_model(2, 0.008, 0.0082, 680.0, 7850.0, 1516.5 * 1e6, 17700.0, 1100.0 * 1e6, 20.0)
    print(f"基础公式测试：理论计算残余速度 (Q235A): {test_vr:.2f} m/s")

    # Step 2: 采样数据生成与加载
    raw_df = generate_dataset_file(50000)
    dataset_file = os.path.join(OUTPUT_DIR, 'ballistic_dataset.csv')
    feat_tensor, label_tensor, meta_tensor, preprocessor = load_and_normalize(dataset_file)

    # Step 3: Meta PI-CGAN 协同训练
    G = train_meta_pi_cgan(feat_tensor, label_tensor, meta_tensor, preprocessor)

    # Step 4: 评估与散点图验证
    test_dataset = PenetrationDataset(feat_tensor, label_tensor, meta_tensor)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)
    evaluate_and_plot(G, test_loader, preprocessor, DEVICE)

    # Step 5: 应用生成器生成指定材料特性的数据
    generate_data(G, 500, preprocessor, raw_df, target_material_idx=2)
    print("\n[Meta PI-CGAN] 所有模型训练及数据生成任务已顺利完成。")


