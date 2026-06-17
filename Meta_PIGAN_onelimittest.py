import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader


import random
from data_preprocessing import preprocess_meta_pipeline
from data_preprocessing import DataPreprocessor
from visualize import load_data
from config import *

# 定义双阶段 Epoch (例如前 3000 轮混合，后 2000 轮微调)
WARMUP_EPOCHS = 300
TOTAL_EPOCHS = 500
META_PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
# 一键获取所有数据包
combined_bundle, real_bundle, preprocessor = preprocess_meta_pipeline(
    phys_path=PHYSICS_DATA_PATH,
    real_path=TRAIN_CSV_PATH,
    feature_cols=META_PHYSICAL_FEATURES,
    label_col=LABEL_FEATURE,
    material_id_col=MATERIAL_ID_FEATURE
)
from physics_model import hybrid_physics_model
from physics_models import carve_model
from physics_models import shijie_model, xie_zhangjian_model

random.seed(2026)


def call_specific_physics_model(material_idx, d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta):
    try:
        # 张健模型返回值是 (V50, Vr)
        _, Vr = xie_zhangjian_model(
            diameter=d, 
            h=h, 
            theta_deg=theta, 
            Vi=Vi, 
            rho_t=rho_t, 
            rho_p=rho_p, 
            sig_st=Y_t, 
            sig_sp=Y_p
        )
    except Exception as e:
        # 打印错误以便调试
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
    # 确保 vr_generated 是一维数组
    if vr_generated.ndim == 0: vr_generated = np.array([vr_generated])

    physics_scores = []
    for i in range(batch_size):
        params = real_features[i]
        # 强制调用修改后的单物理模型
        vr_theoretical = call_specific_physics_model(0, *params) # 调用单物理模型

        
        # 计算相对误差
        # 如果理论值和生成值都是0，说明物理一致
        if vr_theoretical < 1e-3 and vr_generated[i] < 1e-1:
            rel_error = 0.0
        else:
            rel_error = np.abs(vr_generated[i] - vr_theoretical) / (np.abs(vr_theoretical) + 10.0) # 加10防止分母过小
        
        # 高斯核评分
        score = np.exp(-0.5 * (rel_error / kappa)**2)
        physics_scores.append(score)

    return torch.FloatTensor(physics_scores).to(device).view(-1, 1)



META_PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
class MetaPenetrationDataset(Dataset):
    def __init__(self, features, labels, material_idxs):
        self.features = torch.FloatTensor(features) if not isinstance(features, torch.Tensor) else features
        self.labels = torch.FloatTensor(labels).view(-1, 1) if not isinstance(labels, torch.Tensor) else labels
        # 修正这里：确保 material_idxs 被正确保存为 Tensor
        self.material_idxs = torch.LongTensor(material_idxs) if not isinstance(material_idxs, torch.Tensor) else material_idxs
        
    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.material_idxs[idx]

def load_and_normalize_data():#只调用一个文件
    print("=" * 50 + "\nLoading data...\n" + "=" * 50)
    # `visualize.load_data` 返回合并并清洗后的单个 DataFrame
    full_df = load_data(TRAIN_CSV_PATH, TEST_CSV_PATH)
    # 如果需要单独的 train/test，可从文件分别读取
    train_df = pd.read_csv(TRAIN_CSV_PATH, encoding='utf-8-sig')
    test_df = pd.read_csv(TEST_CSV_PATH, encoding='utf-8-sig')
    preprocessor = DataPreprocessor(min_max_path=MIN_MAX_PATH)
    # 注意：DataPreprocessor.fit 只计算并保存归一化参数，不返回 tensors
    preprocessor.fit(pd.concat([train_df, test_df], axis=0), META_PHYSICAL_FEATURES, LABEL_FEATURE)
    # 转换为 tensors
    train_features = preprocessor.transform(train_df)
    train_labels = torch.tensor(pd.to_numeric(train_df[LABEL_FEATURE], errors='coerce').fillna(preprocessor.median_values[LABEL_FEATURE]).astype(float).values).view(-1,1)
    test_features = preprocessor.transform(test_df)
    test_labels = torch.tensor(pd.to_numeric(test_df[LABEL_FEATURE], errors='coerce').fillna(preprocessor.median_values[LABEL_FEATURE]).astype(float).values).view(-1,1)
    return train_features.numpy(), train_labels.numpy(), test_features.numpy(), test_labels.numpy(), preprocessor


def load_dual_datasets_and_normalize():
    """加载合成数据和实验数据，并将其打包成 (features, labels, material_ids) 的 Tensor 元组"""
    print("=" * 50 + "\nLoading Meta-Datasets...\n" + "=" * 50)
    
    # 1. 读取 CSV
    df_phys = pd.read_csv('WarmUpData_generate/multi_material_physics_dataset.csv', encoding='utf-8-sig')
    df_real = pd.read_csv('WarmUpData_generate/multi_material_physics_dataset.csv', encoding='utf-8-sig')

    # 2. 确定列名 (确保与 config.py 中的一致)
    # 物理特征列: d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta
    feat_cols = META_PHYSICAL_FEATURES 
    label_col = 'Vr'
    meta_col = 'material_id'

    # 3. 初始化并拟合预处理器 (基于合并数据以确保尺度统一)
    df_all = pd.concat([df_phys, df_real], axis=0)
    preprocessor = DataPreprocessor()
    # 这里的 fit 需要处理特征列和标签列
    preprocessor.fit(df_all, feat_cols, label_col)

    # 4. 定义转换函数：将 DF 转换为 (Tensor, Tensor, Tensor)
    def create_bundle(df):
        # 物理特征 -> 归一化 Tensor [N, 8]
        feat_tensor = preprocessor.transform(df)
        # 标签 -> Tensor [N, 1] (转换为数值类型，无法转换的用中位数填充)
        label_values = pd.to_numeric(df[label_col], errors='coerce').fillna(preprocessor.median_values[label_col]).astype(float).values
        label_tensor = torch.tensor(label_values, dtype=torch.float).view(-1, 1)
        # 材料ID -> Tensor [N] (注意是 Long 类型，用于 Embedding)
        meta_values = pd.to_numeric(df[meta_col], errors='coerce').fillna(0).astype(int).values
        meta_tensor = torch.tensor(meta_values, dtype=torch.long)
        return (feat_tensor, label_tensor, meta_tensor)

    # 5. 准备 Bundle
    # 混合数据包 (用于 Warm-up)
    df_combined = pd.concat([df_phys, df_real], axis=0).sample(frac=1).reset_index(drop=True)
    combined_bundle = create_bundle(df_combined)
    
    # 纯实验数据包 (用于 Fine-tune)
    real_bundle = create_bundle(df_real)

    # 返回三个对象：混合包(3个tensor), 实验包(3个tensor), 预处理器
    return combined_bundle, real_bundle, preprocessor


class Generator(nn.Module):
    def __init__(self, latent_dim, Physical_dim, Meta_Dim, num_materials, hidden_dims, output_scale=1000):
        """
        Args:
            latent_dim: 随机噪声维度 (10)
            Physical_dim: 物理工况维度 (8)
            Meta_Dim: 元特征嵌入维度 (4)
            num_materials: 材料种类的总数 (例如 3: Q235, Q245, Aluminum)
            hidden_dims: 隐藏层神经元列表
            output_scale: 输出缩放系数
        """
        super(Generator, self).__init__()
        self.output_scale = output_scale
        
        # 1. 增加元特征嵌入层 (Meta Embedding)
        # 它将材料的数字 ID (0, 1, 2...) 转换为 Meta_Dim 维度的连续向量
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
        layers.append(nn.Softplus()) # 强制使输出 Vr >= 0
        self.model = nn.Sequential(*layers)

    def forward(self, noise, physical_condition, material_idx):
        """
        Args:
            noise: 随机噪声 [batch_size, latent_dim]
            physical_condition: 物理特征 [batch_size, Physical_dim]
            material_idx: 材料索引 [batch_size] (整型)
        """
        # 2. 将材料 ID 转换为元特征向量
        meta_feat = self.material_embedding(material_idx) # [batch_size, Meta_Dim]
        
        # 3. 三者拼接: 噪声 + 物理工况 + 元特征
        x = torch.cat([noise, physical_condition, meta_feat], dim=1) 
        
        return self.model(x) * 3000


class Discriminator(nn.Module):
    def __init__(self, Physical_dim, Meta_Dim, num_materials, hidden_dims):
        """
        Args:
            Physical_dim: 物理工况维度 (8)
            Meta_Dim: 元特征嵌入维度 (4)
            num_materials: 材料总数
            hidden_dims: 隐藏层神经元列表
        """
        super(Discriminator, self).__init__()
        
        # 1. 引入与生成器对应的材料嵌入层
        # 判别器也需要通过学习 Embedding 来理解不同材料的“真实性边界”
        self.material_embedding = nn.Embedding(num_materials, Meta_Dim)
        
        layers = []
        # 总输入维度 = 物理工况(8) + 标签(1) + 物理得分(1) + 元特征(4) = 14
        input_dim = Physical_dim + 1 + 1 + Meta_Dim 
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim), 
                nn.LeakyReLU(0.2), 
                nn.Dropout(0.3)
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Sigmoid()) # 输出 0~1 之间的概率
        self.model = nn.Sequential(*layers)

    def forward(self, physical_condition, label, physics_score, material_idx):
        """
        Args:
            physical_condition: 物理工况 [batch, 8]
            label: 深度/速度标签 [batch, 1]
            physics_score: 物理一致性得分 [batch, 1]
            material_idx: 材料索引 [batch] (整型)
        """
        # 2. 提取材料元特征
        meta_feat = self.material_embedding(material_idx) # [batch, 4]
        
        if label.dim() == 1:
            label = label.unsqueeze(1)
        if physics_score.dim() == 1:
            physics_score = physics_score.unsqueeze(1)
            
        # 3. 维度拼接：包含材料背景信息
        x = torch.cat([physical_condition, label, physics_score, meta_feat], dim=1)
        
        return self.model(x)


def train_meta_pigan(combined_bundle, real_data_bundle, preprocessor):
    """
    双阶段训练 Meta-PIGAN
    combined_bundle: (features, labels, material_idxs) -> 物理合成 + 实验数据
    real_data_bundle: (features, labels, material_idxs) -> 仅实验数据
    """
    print("=" * 50 + "\nInitializing Meta-PIGAN model...\n" + "=" * 50)
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')

    # 1. 准备两个阶段的 DataLoader
    # 阶段1: 混合数据
    feat_c, lab_c, meta_c = combined_bundle
    dataset_combined = MetaPenetrationDataset(feat_c, lab_c, meta_c)
    loader_combined = DataLoader(dataset_combined, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    # 阶段2: 纯实验数据
    feat_r, lab_r, meta_r = real_data_bundle
    dataset_real = MetaPenetrationDataset(feat_r, lab_r, meta_r)
    loader_real = DataLoader(dataset_real, batch_size=min(len(feat_r), BATCH_SIZE), shuffle=True)

    # 2. 初始化 Meta 模型 (Physical_dim=8, Meta_Dim=4, num_materials=4)
    num_mat = NUM_MATERIALS # 引用 config 中的变量
    
    G = Generator(LATENT_DIM, 8, 4, num_mat, GENERATOR_HIDDEN_DIMS).to(device)
    D = Discriminator(8, 4, num_mat, DISCRIMINATOR_HIDDEN_DIMS).to(device)

    # 3. 优化器与调度器
    optimizer_G = optim.Adam(G.parameters(), lr=LEARNING_RATE_G, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=LEARNING_RATE_D, betas=(0.5, 0.999))
    scheduler_G = optim.lr_scheduler.StepLR(optimizer_G, step_size=2000, gamma=0.8)
    scheduler_D = optim.lr_scheduler.StepLR(optimizer_D, step_size=2000, gamma=0.9)
    criterion = nn.BCELoss()

    # 统计量用于分布匹配损失 (针对实验数据)
    target_mean = torch.tensor(lab_r.mean(), device=device)
    target_std = torch.tensor(lab_r.std(), device=device)

    training_history = []
    print("=" * 50 + "\nStart dual-stage training...\n" + "=" * 50)
    start_time = time.time()


    for epoch in range(1, TOTAL_EPOCHS + 1):
        epoch_start_time = time.time()
        
        # 【核心逻辑：阶段切换】
        if epoch <= WARMUP_EPOCHS:
            current_loader = loader_combined
            stage_tag = "Warm-up"
        else:
            current_loader = loader_real
            stage_tag = "Fine-tune"

        d_losses, g_losses, avg_fake_physics = [], [], []

        for real_phys_cond, real_vr, m_idx in current_loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond, real_vr, m_idx = real_phys_cond.to(device), real_vr.to(device), m_idx.to(device)

            # 标签平滑
            real_label_smooth = torch.FloatTensor(batch_sz, 1).uniform_(0.9, 1.0).to(device)
            fake_label_smooth = torch.FloatTensor(batch_sz, 1).uniform_(0.0, 0.1).to(device)

            # A. 计算真实数据的 Meta 物理一致性得分
            real_physics_scores = compute_physics_consistency_meta(
                real_phys_cond, real_vr, m_idx, preprocessor
            )

            # B. 生成器产生假残余速度
            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            fake_vr = G(noise, real_phys_cond, m_idx)

            # C. 计算生成数据的 Meta 物理一致性得分
            fake_physics_scores = compute_physics_consistency_meta(
                real_phys_cond, fake_vr, m_idx, preprocessor
            )

            # D. 训练判别器 D
            optimizer_D.zero_grad()
            # 判别器现在输入：物理特征 + 速度 + 物理分 + 材料ID(Embedding)
            d_real_out = D(real_phys_cond, real_vr, real_physics_scores, m_idx)
            d_fake_out = D(real_phys_cond, fake_vr.detach(), fake_physics_scores.detach(), m_idx)
            
            d_loss = criterion(d_real_out, real_label_smooth) + criterion(d_fake_out, fake_label_smooth)
            d_loss.backward()
            optimizer_D.step()

            # E. 训练生成器 G
            optimizer_G.zero_grad()
            d_fake_output_for_g = D(real_phys_cond, fake_vr, fake_physics_scores, m_idx)
            
            g_adv_loss = criterion(d_fake_output_for_g, real_label_smooth) # 对抗损失
            # 分布匹配损失 (保持生成数据在实验值分布内)，用 L1 并降低权重以避免模式崩塌
            g_dist_loss = torch.abs(fake_vr.mean() - target_mean) + torch.abs(fake_vr.std() - target_std)

            # 物理分越高（越接近1），loss越小 —— 给物理奖励一个正权重以引导生成器
            g_physics_reward_loss = torch.mean(1.0 - fake_physics_scores)
            g_loss = 0.7 * g_adv_loss + 10.0 * g_dist_loss + 1.0 * g_physics_reward_loss
            g_loss.backward()
            optimizer_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            avg_fake_physics.append(fake_physics_scores.mean().item())

        scheduler_G.step()
        scheduler_D.step()

        # 日志记录 (略)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{TOTAL_EPOCHS}] Stage: {stage_tag} | D Loss: {np.mean(d_losses):.4f} | "
                  f"G Loss: {np.mean(g_losses):.4f} | Eta_fake: {np.mean(avg_fake_physics):.3f}")

    # 保存模型
    torch.save(G.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pigan_g.pth'))
    torch.save(D.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pigan_d.pth'))
    return G, D


def generate_data(G, num_samples, preprocessor, target_material_idx=0):

    print("=" * 50 + f"\nGenerating {num_samples} samples...\n" + "=" * 50)
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    G.eval()

    train_df = load_data(TRAIN_CSV_PATH, TEST_CSV_PATH)
    train_df_filtered = train_df[train_df['Vi'] < 1500]

    sampled_conditions = train_df_filtered[META_PHYSICAL_FEATURES].sample(n=num_samples, replace=True).values
    normalized_conditions = np.zeros_like(sampled_conditions)
    for i, fname in enumerate(META_PHYSICAL_FEATURES):
        min_val, max_val = preprocessor.min_values[fname], preprocessor.max_values[fname]
        normalized_conditions[:, i] = (sampled_conditions[:, i] - min_val) / (max_val - min_val)

    generated_data = []
    with torch.no_grad():
        for i in range(0, num_samples, BATCH_SIZE):
            batch_conditions = torch.FloatTensor(normalized_conditions[i:i + BATCH_SIZE]).to(device)
            noise = torch.randn(batch_conditions.size(0), LATENT_DIM, device=device)
            # 修正调用：这里显式传入 material_idx
            m_idx = torch.full((batch_conditions.size(0),), target_material_idx, dtype=torch.long).to(device)
            fake_labels = G(noise, batch_conditions, m_idx).cpu().numpy()
            batch_data = np.hstack([sampled_conditions[i:i + batch_conditions.size(0)], fake_labels])
            generated_data.append(batch_data)

    generated_data = np.vstack(generated_data)

    df_result = pd.DataFrame(generated_data, columns=META_PHYSICAL_FEATURES + ['Vr'])
    df_result['material_id'] = target_material_idx

    output_path = os.path.join(OUTPUT_DIR, f'meta_gen_material_{target_material_idx}.csv')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_result.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"Generated data saved to: {output_path}")
    return df_result


def main():
    print("Step 1: Load data")

    combined_bundle, real_bundle, preprocessor = load_dual_datasets_and_normalize()



    print("\nStep 2: Train META-PIGAN model")
    G, D = train_meta_pigan(combined_bundle, real_bundle, preprocessor)
    print("\nStep 3: Generate synthetic data")
    generate_data(G, 500, preprocessor, target_material_idx=2)
    print("\nAll tasks completed!")

# d,h,Vi,rho_t,Y_t,rho_p,Y_p,theta,material_id,Vr
if __name__ == "__main__":
    rho_t_steel = 7850.0          # 靶板密度 (kg/m^3)
    E_steel = 97.203 * 1e9        # 杨氏模量 (97.203 GPa -> Pa)
    Y_t_steel = 1516.5 * 1e6      # 极限强度 (1516.5 MPa -> Pa)，对应公式中的 sig_st

    # 2. 弹丸参数 (93W 钨合金)
    rho_p_93w = 17700.0           # 密度 (kg/m^3)
    Y_p_93w = 1100.0 * 1e6        # 屈服强度 (1100 MPa -> Pa)，对应公式中的 sig_sp

    # 3. 设定一个典型的试验工况 (例如：11mm钨球 侵彻 12mm靶板)
    d_test = 0.008                # 弹径 8mm
    h_test = 0.0082                # 靶厚 8mm
    Vi_test = 680               # 入射速度 800m/s
    theta_test = 20.0              # 入射角度 20°
    test_vr = call_specific_physics_model(
    material_idx=2,           # ID 2 指向张健公式
    d=d_test, 
    h=h_test, 
    Vi=Vi_test, 
    rho_t=rho_t_steel, 
    Y_t=Y_t_steel,            # 传入极限强度
    rho_p=rho_p_93w, 
    Y_p=Y_p_93w, 
    theta=theta_test
)
    print(f"张健公式测试输出: {test_vr} m/s") # 应该输出一个 0~800 之间的数
    main()

