import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score

from physics_models import xie_zhangjian_model

# ==========================================
# 1. 数据准备与预处理
# ==========================================
class PenetrationDataset(Dataset):
    def __init__(self, csv_path):
        # 读取数据
        df = pd.read_csv(csv_path)
        
        # 定义特征列和标签列
        self.feat_cols = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta', 'material_id']
        
        self.label_col = 'Vr'
        
        # 提取数据
        X = df[self.feat_cols].values.astype(np.float32)
        y = df[self.label_col].values.astype(np.float32).reshape(-1, 1)
        
        # --- 归一化 (Min-Max Scaling) ---
        # GAN 对数据量级很敏感，统一缩放到 [0, 1]
        self.x_min, self.x_max = X.min(axis=0), X.max(axis=0)
        self.y_min, self.y_max = y.min(), y.max()
        
        X = (X - self.x_min) / (self.x_max - self.x_min + 1e-9)
        y = (y - self.y_min) / (self.y_max - self.y_min + 1e-9)
        
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    def denormalize_y(self, y_norm):
        """将归一化的 Vr 还原回物理单位"""
        return y_norm * (self.y_max - self.y_min + 1e-9) + self.y_min

# ==========================================
# 2. 经典模型定义
# ==========================================
class Generator(nn.Module):
    def __init__(self, latent_dim, cond_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid() # 输出归一化在 [0, 1] 之间
        )

    def forward(self, noise, cond): # 修复：只接收噪声和工况
        return self.model(torch.cat([noise, cond], dim=1))

class Discriminator(nn.Module):
    def __init__(self, cond_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(cond_dim + 1+1, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, cond, label, phys_score): # 修复：增加 phys_score 参数
        return self.model(torch.cat([cond, label, phys_score], dim=1))
    
    
def compute_physics_score(real_cond, vr_norm, dataset, kappa=0.1, debug=True, source='unknown'):
    """计算生成数据的物理得分"""
    # 1. 还原物理量级
    # 统一使用 dataset 内部的 min/max 和 epsilon 确保还原精度
    eps = 1e-9
    cond_phys = real_cond.cpu().numpy() * (dataset.x_max - dataset.x_min + eps) + dataset.x_min
    vr_phys = vr_norm.detach().cpu().numpy() * (dataset.y_max - dataset.y_min + eps) + dataset.y_min
    
    # 动态映射列名到索引，防止顺序错乱
    col_map = {name: i for i, name in enumerate(dataset.feat_cols)}
    
    physics_scores = []
    comparison_data = []

    for i in range(len(vr_phys)):
        p = cond_phys[i]
        
        # 调用物理模型 (确保参数与数据生成脚本完全一致)
        # 注意：sig_st 对应 Y_t, sig_sp 对应 Y_p
        _, vr_theo = xie_zhangjian_model(
            diameter=p[col_map['d']],
            h=p[col_map['h']],
            theta_deg=p[col_map['theta']],
            Vi=p[col_map['Vi']],
            rho_t=p[col_map['rho_t']],
            rho_p=p[col_map['rho_p']],
            sig_st=p[col_map['Y_t']],
            sig_sp=p[col_map['Y_p']]
        )

        # 处理模型异常返回
        vr_theo = vr_theo if vr_theo is not None else 0.0
        
        # 计算相对误差
        actual_vr = vr_phys[i][0]
        rel_err = np.abs(actual_vr - vr_theo) / (vr_theo + 10.0)
        score = np.exp(-0.5 * (rel_err / kappa)**2)
        physics_scores.append(score)
        
        if debug and i < 5:
            comparison_data.append((actual_vr, vr_theo))

    if debug and comparison_data:
        print(f"\n--- 物理一致性校验 (当前 Batch) [{source}] ---")
        for idx, (exp, theo) in enumerate(comparison_data):
            print(f"样本 {idx} | 来源: {source} | 标签(Exp): {exp:6.2f} m/s | 物理(Theo): {theo:6.2f} m/s | 误差: {abs(exp-theo):.2f}")
        print("----------------------------------\n")

    return torch.FloatTensor(np.array(physics_scores)).to(real_cond.device).view(-1, 1)
# ==========================================
# 3. 训练与绘图
# ==========================================
def run_classic_gan():
    # 配置
    LATENT_DIM = 10
    COND_DIM = 9  # 8个物理参数 + 1个材料ID
    BATCH_SIZE = 32
    EPOCHS = 200
    LR = 0.0002
    CSV_PATH = './WarmUpData_generate/multi_material_physics_dataset.csv'
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not os.path.exists(CSV_PATH):
        print(f"错误: 找不到文件 {CSV_PATH}")
        return

    # 加载数据
    dataset = PenetrationDataset(CSV_PATH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 实例化
    G = Generator(LATENT_DIM, COND_DIM).to(DEVICE)
    D = Discriminator(COND_DIM).to(DEVICE)
    opt_G = optim.Adam(G.parameters(), lr=2*LR, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=0.0002*LR, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    criterion_mse = nn.MSELoss()

    history = {'d_loss': [], 'g_loss': []}

    print("开始训练经典 GAN...")
    for epoch in range(EPOCHS):
        d_epoch_loss, g_epoch_loss = 0, 0
        is_debug_epoch = (epoch % 100 == 0)  # 每100个epoch打印一次物理模型对比
        for i, (real_cond, real_vr) in enumerate(dataloader):
            batch_sz = real_cond.size(0)
            real_cond, real_vr = real_cond.to(DEVICE), real_vr.to(DEVICE)
            
                    # 只在 debug 轮次的第一个 batch 打印信息
            show_info = is_debug_epoch and (i == 0)
            # 计算物理得分

            real_phys_score = compute_physics_score(real_cond, real_vr, dataset, debug=show_info, source='real')

            # 训练判别器 D
            opt_D.zero_grad()
            # 真样本
            pred_real = D(real_cond, real_vr, real_phys_score)
            loss_real = criterion(pred_real, torch.ones(batch_sz, 1).to(DEVICE))
            # 假样本
            noise = torch.randn(batch_sz, LATENT_DIM).to(DEVICE)
            fake_vr = G(noise, real_cond)
            # 计算假样本的物理得分
            fake_phys_score = compute_physics_score(real_cond, fake_vr, dataset, debug=show_info, source='fake')
            
            pred_fake = D(real_cond, fake_vr.detach(), fake_phys_score.detach())
            loss_fake = criterion(pred_fake, torch.zeros(batch_sz, 1).to(DEVICE))
            
            d_loss = loss_real + loss_fake
            d_loss.backward()
            opt_D.step()

            # 训练生成器 G
            opt_G.zero_grad()
            # 拟合真实标签已注释
            #pred_g = D(real_cond, fake_vr, fake_phys_score)
            #pred_g = D(real_cond, fake_vr)
            pred_g = D(real_cond, fake_vr, fake_phys_score)
            loss_adv = criterion(pred_g, torch.ones(batch_sz, 1).to(DEVICE)) # 对抗损失
            loss_mse = criterion_mse(fake_vr, real_vr) # 有监督损失（确保 R2）

            #g_loss = criterion(pred_g, torch.ones(batch_sz, 1).to(DEVICE))
            g_loss = loss_adv + loss_mse
            g_loss.backward()
            opt_G.step()

            d_epoch_loss += d_loss.item()
            g_epoch_loss += g_loss.item()

        history['d_loss'].append(d_epoch_loss / len(dataloader))
        history['g_loss'].append(g_epoch_loss / len(dataloader))

        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] | D Loss: {history['d_loss'][-1]:.4f} | G Loss: {history['g_loss'][-1]:.4f}")

    # --- 最终评估与可视化 ---
    G.eval()
    with torch.no_grad():
        # 取全部数据进行测试
        all_cond = dataset.X.to(DEVICE)
        noise = torch.randn(len(all_cond), LATENT_DIM).to(DEVICE)
        y_pred_norm = G(noise, all_cond).cpu().numpy()
        y_true_norm = dataset.y.numpy()

        # 反归一化
        y_pred = dataset.denormalize_y(y_pred_norm)
        y_true = dataset.denormalize_y(y_true_norm)

    # 绘图
    plt.figure(figsize=(12, 5))
    
    # 1. Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['d_loss'], label='D Loss')
    plt.plot(history['g_loss'], label='G Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Process')
    plt.legend()

    # 2. 预测对比散点图
    plt.subplot(1, 2, 2)
    plt.scatter(y_true, y_pred, alpha=0.5, color='darkcyan')
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    r2 = r2_score(y_true, y_pred)
    plt.xlabel('Experimental Vr (m/s)')
    plt.ylabel('GAN Generated Vr (m/s)')
    plt.title(f'Regression Result (R² = {r2:.3f})')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_classic_gan()