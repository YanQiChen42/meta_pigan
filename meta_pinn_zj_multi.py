import os
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

# =====================================================================
# 1. 参数配置 (Configuration)
# =====================================================================
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
WARMUP_EPOCHS = 150
TOTAL_EPOCHS = 300
BATCH_SIZE = 128
LATENT_DIM = 10
META_DIM = 4         # 材料ID映射为4维连续向量
NUM_MATERIALS = 5    # 材料种类总数 (0~4)

LEARNING_RATE_G = 1e-4
LEARNING_RATE_D = 1e-4
KAPPA_PHYSICS = 0.1   # 物理一致性评分核宽度系数
OUTPUT_DIR = 'GeneratedData'
MODEL_OUTPUT_DIR = 'SavedModels'

META_PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
LABEL_FEATURE = 'Vr'

# =====================================================================
# 2. 核心物理模型 (Xie-Zhangjian Formula)
# =====================================================================
def xie_zhangjian_universal_calc(diameter, h, theta_deg, Vi, material_id, rho_t, sig_st, rho_p=17700.0, sig_sp=955e6):
    """
    基于材料 ID 检索对应拟合系数，计算理论残余速度 Vr
    """
    # 5 种材料拟合系数 [a1, a2, a3, a4, a5]
    coeffs_map = {
        0: [1006.4354, 0.7594, 0.57954, -0.13900, 0.94092],  # 22SiMn2TiB
        1: [1043.1937, 0.74948, 0.60382, -0.16073, 0.96081],  # Q345E
        2: [1078.9612, 0.87047, 0.63779, -0.09968, 0.77184],  # Q235A
        3: [1026.2234, 0.76218, 0.58868, -0.12750, 0.89527],  # 2A12
        4: [1053.2306, 1.16890, 0.61260, 5.47e-05, 0.95967]   # 2pi_Armor
    }
    
    a = coeffs_map.get(int(material_id), [1078.9612, 0.87047, 0.63779, -0.09968, 0.77184]) # 默认使用 Q235A
    
    d = max(float(diameter), 1e-7)
    h_val = float(h)
    theta_rad = np.radians(theta_deg)
    
    cos_val = np.cos(theta_rad)
    sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
    h_d_ratio = h_val / d

    # 计算 V50
    term_mat = ((rho_t / rho_p)**a[2]) * ((sig_st / sig_sp)**a[3])
    v50 = a[0] * (h_d_ratio**a[1]) * term_mat * (sec_theta**a[4])

    # 计算残余速度 Vr
    m_p = (np.pi * d**3 / 6.0) * rho_p
    m_plug = (np.pi * d**2 / 4.0) * (h_val * sec_theta) * rho_t
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        Vr = mass_ratio * np.sqrt(max(Vi**2 - v50**2, 0.0))
    else:
        Vr = 0.0

    return Vr

# =====================================================================
# 3. 数据生成与预处理器 (Data Pipeline)
# =====================================================================
def generate_dataset_file(num_per_material=1000):
    """生成包含5种材料的物理合成数据集"""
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

    for mat_name, rt, st, mid in materials:
        for _ in range(num_per_material):
            d = rng.uniform(0.005, 0.012)
            h = rng.uniform(0.002, 0.020)
            theta = rng.uniform(0, 60.0)
            vi = rng.uniform(400.0, 1800.0)
            
            vr = xie_zhangjian_universal_calc(d, h, theta, vi, mid, rt, st, rho_p, sig_sp)
            
            data_rows.append({
                'd': d, 'h': h, 'Vi': vi, 'theta': theta,
                'material_id': mid, 'rho_t': rt, 'Y_t': st,
                'rho_p': rho_p, 'Y_p': sig_sp, 'Vr': vr
            })
            
    df = pd.DataFrame(data_rows)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_path = os.path.join(OUTPUT_DIR, 'multi_material_ballistic_dataset.csv')
    df.to_csv(file_path, index=False, encoding='utf-8-sig')
    print(f"Dataset generated at: {file_path}")
    return df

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

    def transform(self, df, feature_cols):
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

# =====================================================================
# 4. 神经网络结构 (Generator & Discriminator with Meta Embedding)
# =====================================================================
class Generator(nn.Module):
    def __init__(self, latent_dim, physical_dim, meta_dim, num_materials, hidden_dims):
        super(Generator, self).__init__()
        # 元特征嵌入层，将 material_id 映射至 meta_dim 空间
        self.material_embedding = nn.Embedding(num_materials, meta_dim)
        
        layers = []
        input_dim = latent_dim + physical_dim + meta_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3)
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Softplus())  # 保证输出速度 >= 0
        self.model = nn.Sequential(*layers)

    def forward(self, noise, physical_condition, material_idx):
        meta_feat = self.material_embedding(material_idx)
        x = torch.cat([noise, physical_condition, meta_feat], dim=1)
        return self.model(x) * 2000.0  # 反归一化缩放因子，匹配最大估计速度

class Discriminator(nn.Module):
    def __init__(self, physical_dim, meta_dim, num_materials, hidden_dims):
        super(Discriminator, self).__init__()
        self.material_embedding = nn.Embedding(num_materials, meta_dim)
        
        layers = []
        # 输入：物理工况 + 真实/生成速度 + 物理分 + 材料嵌入元特征
        input_dim = physical_dim + 1 + 1 + meta_dim 
        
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
# 5. 动态物理一致性评分 (Physics Score Retrieval)
# =====================================================================
def compute_physics_consistency_meta(data_tensor, label_vr, material_idxs, preprocessor, kappa=KAPPA_PHYSICS):
    """
    根据输入的材料ID (material_idx)，调用对应材料系数的张健公式，评估生成数据的物理合理性
    """
    device = data_tensor.device
    batch_size = data_tensor.shape[0]
    
    # 特征反归一化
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
        d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta = params
        mat_id = int(material_ids[i])
        
        # 检索对应公式系数并计算理论 Vr
        vr_theoretical = xie_zhangjian_universal_calc(
            diameter=d, h=h, theta_deg=theta, Vi=Vi, material_id=mat_id,
            rho_t=rho_t, sig_st=Y_t, rho_p=rho_p, sig_sp=Y_p
        )
        
        # 计算相对误差
        if vr_theoretical < 1e-3 and vr_generated[i] < 1e-1:
            rel_error = 0.0
        else:
            rel_error = np.abs(vr_generated[i] - vr_theoretical) / (np.abs(vr_theoretical) + 10.0)
        
        # 使用高斯核映射为 0~1 的物理评分
        score = np.exp(-0.5 * (rel_error / kappa)**2)
        physics_scores.append(score)

    return torch.FloatTensor(physics_scores).to(device).view(-1, 1)

# =====================================================================
# 6. 双阶段训练逻辑 (Dual-Stage Training)
# =====================================================================
def train_meta_pigan(combined_bundle, real_bundle, preprocessor):
    device = torch.device(DEVICE)

    # 阶段1 (Warm-up): 混合物理和模拟数据
    feat_c, lab_c, meta_c = combined_bundle
    dataset_combined = MetaPenetrationDataset(feat_c, lab_c, meta_c)
    loader_combined = DataLoader(dataset_combined, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    # 阶段2 (Fine-tune): 目标实验或高质量数据
    feat_r, lab_r, meta_r = real_bundle
    dataset_real = MetaPenetrationDataset(feat_r, lab_r, meta_r)
    loader_real = DataLoader(dataset_real, batch_size=min(len(feat_r), BATCH_SIZE), shuffle=True)

    G = Generator(LATENT_DIM, len(META_PHYSICAL_FEATURES), META_DIM, NUM_MATERIALS, [64, 128, 256]).to(device)
    D = Discriminator(len(META_PHYSICAL_FEATURES), META_DIM, NUM_MATERIALS, [256, 128, 64]).to(device)

    optimizer_G = optim.Adam(G.parameters(), lr=LEARNING_RATE_G, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=LEARNING_RATE_D, betas=(0.5, 0.999))
    
    scheduler_G = optim.lr_scheduler.StepLR(optimizer_G, step_size=100, gamma=0.8)
    scheduler_D = optim.lr_scheduler.StepLR(optimizer_D, step_size=100, gamma=0.9)
    criterion = nn.BCELoss()

    target_mean = torch.tensor(lab_r.mean(), device=device)
    target_std = torch.tensor(lab_r.std(), device=device)

    print("开始 Meta-PIGAN 训练...")
    for epoch in range(1, TOTAL_EPOCHS + 1):
        # 阶段切换选择数据源
        if epoch <= WARMUP_EPOCHS:
            current_loader = loader_combined
            stage_tag = "Warm-up"
        else:
            current_loader = loader_real
            stage_tag = "Fine-tune"

        d_losses, g_losses, avg_physics_scores = [], [], []

        for real_phys_cond, real_vr, m_idx in current_loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond = real_phys_cond.to(device)
            real_vr = real_vr.to(device)
            m_idx = m_idx.to(device)

            # 标签平滑
            real_label = torch.FloatTensor(batch_sz, 1).uniform_(0.9, 1.0).to(device)
            fake_label = torch.FloatTensor(batch_sz, 1).uniform_(0.0, 0.1).to(device)

            # 评估真实数据的物理一致性评分
            real_physics_scores = compute_physics_consistency_meta(real_phys_cond, real_vr, m_idx, preprocessor)

            # 生成器生成数据
            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            fake_vr = G(noise, real_phys_cond, m_idx)

            # 评估生成数据的物理合理性评分
            fake_physics_scores = compute_physics_consistency_meta(real_phys_cond, fake_vr, m_idx, preprocessor)

            # D 训练步骤
            optimizer_D.zero_grad()
            d_real_out = D(real_phys_cond, real_vr, real_physics_scores, m_idx)
            d_fake_out = D(real_phys_cond, fake_vr.detach(), fake_physics_scores.detach(), m_idx)
            
            d_loss = criterion(d_real_out, real_label) + criterion(d_fake_out, fake_label)
            d_loss.backward()
            optimizer_D.step()

            # G 训练步骤
            optimizer_G.zero_grad()
            d_fake_output_for_g = D(real_phys_cond, fake_vr, fake_physics_scores, m_idx)
            
            g_adv_loss = criterion(d_fake_output_for_g, real_label)
            
            # 分布约束损失与物理奖励损失
            g_dist_loss = torch.abs(fake_vr.mean() - target_mean) + torch.abs(fake_vr.std() - target_std)
            g_physics_reward_loss = torch.mean(1.0 - fake_physics_scores)
            
            g_loss = 0.7 * g_adv_loss + 5.0 * g_dist_loss + 1.0 * g_physics_reward_loss
            g_loss.backward()
            optimizer_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            avg_physics_scores.append(fake_physics_scores.mean().item())

        scheduler_G.step()
        scheduler_D.step()

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{TOTAL_EPOCHS}] ({stage_tag}) | D Loss: {np.mean(d_losses):.4f} | "
                  f"G Loss: {np.mean(g_losses):.4f} | Physics Score (Gen): {np.mean(avg_physics_scores):.3f}")

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pigan_g.pth'))
    torch.save(D.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pigan_d.pth'))
    print("Model weights successfully saved.")
    return G, D

# =====================================================================
# 7. 主程序运行入口 (Main Execution Pipeline)
# =====================================================================
if __name__ == "__main__":
    # Step 1: 自动产生物理公式的数据集并作为基础
    print("---- 步骤1: 模拟多材料物理回归数据集 ----")
    raw_df = generate_dataset_file(1000)

    # Step 2: 数据拟合与标准化
    print("\n---- 步骤2: 数据拟合与归一化处理 ----")
    preprocessor = DataPreprocessor()
    preprocessor.fit(raw_df, META_PHYSICAL_FEATURES, LABEL_FEATURE)

    # 提取转换，构造训练束
    feat_tensor = preprocessor.transform(raw_df, META_PHYSICAL_FEATURES)
    label_vals = pd.to_numeric(raw_df[LABEL_FEATURE], errors='coerce').fillna(preprocessor.median_values[LABEL_FEATURE]).values
    label_tensor = torch.tensor(label_vals, dtype=torch.float).view(-1, 1)
    meta_vals = pd.to_numeric(raw_df['material_id'], errors='coerce').fillna(0).astype(int).values
    meta_tensor = torch.tensor(meta_vals, dtype=torch.long)

    # 为了模拟双阶段，本例中用同一数据集的不同扰动或子集，这里简单地拆分前、后半部分进行模拟
    combined_bundle = (feat_tensor, label_tensor, meta_tensor)
    
    # 模拟“精细化阶段数据”：过滤出 material_id 为 2 (Q235A) 的数据作为靶向微调数据
    q235_mask = raw_df['material_id'] == 2
    real_bundle = (
        feat_tensor[q235_mask.values], 
        label_tensor[q235_mask.values], 
        meta_tensor[q235_mask.values]
    )

    # Step 3: Meta-PIGAN 网络训练
    print("\n---- 步骤3: 启动 Meta-PIGAN 训练 ----")
    G, D = train_meta_pigan(combined_bundle, real_bundle, preprocessor)

    # Step 4: 合成新样本测试
    print("\n---- 步骤4: 利用生成器针对特定材料 ID 合成虚拟数据 ----")
    # 生成 500 个材料 2 (Q235A) 的合成数据
    G.eval()
    with torch.no_grad():
        test_size = 500
        # 随机抽取部分标准化物理工况
        sample_indices = np.random.choice(len(feat_tensor), test_size)
        sampled_phys = feat_tensor[sample_indices].to(DEVICE)
        target_m_idx = torch.full((test_size,), 2, dtype=torch.long).to(DEVICE)
        
        noise = torch.randn(test_size, LATENT_DIM, device=DEVICE)
        gen_vr = G(noise, sampled_phys, target_m_idx).cpu().numpy()
        
        print(f"生成的 Q235A 前5个样本虚拟残余速度 Vr: {gen_vr[:5].flatten()}")