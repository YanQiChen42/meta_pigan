import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split

# =====================================================================
# 1. 基础配置 (优化：完全锁定 GPU 随机性)
# =====================================================================
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True  # 保证 CUDA 算子确定性
    torch.backends.cudnn.benchmark = False

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
EPOCHS = 150
MODEL_OUTPUT_DIR = 'SavedModels'
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

# 5类材料对应的物理名义屈服强度(MPa)与延伸率(%)
MATERIAL_PROPS = {
    '22SiMn2TiB': {'yt': 1200.0, 'deltaT': 11.0},
    'Q345E':      {'yt': 345.0,  'deltaT': 22.0},
    'Q235A':      {'yt': 235.0,  'deltaT': 26.0},
    '2A12':       {'yt': 310.0,  'deltaT': 12.0},
    '2pi_Armor':  {'yt': 1400.0, 'deltaT': 10.0}
}

# =====================================================================
# 2. 神经网络结构定义 (优化：加入 BatchNorm1d 自动归一化与 ReLU 物理约束)
# =====================================================================
class FCNNNet(nn.Module):
    def __init__(self, input_dim=8):
        super(FCNNNet, self).__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),  # 【新增】输入层批归一化，解决特征尺度不均衡问题
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.ReLU()                   # 【新增】ReLU激活函数，限制输出 V_r 必须大于等于0，防止负速度干扰二分查找
        )
        
    def forward(self, x):
        return self.net(x)


class BallisticDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets).view(-1, 1)
        
    def __len__(self):
        return len(self.features)
        
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

# =====================================================================
# 3. 主训练程序
# =====================================================================
def main():
    dataset_path = os.path.join('GeneratedData', 'ballistic_dataset.csv')
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"未找到基础数据集: {dataset_path}，请先运行 pi_cgan_meta.py 生成数据。")

    print("正在加载数据并换算物理特征尺度...")
    df = pd.read_csv(dataset_path, encoding='utf-8-sig')

    # 3.1 提取物性参数映射并换算为与 MATLAB 验证集匹配的单位尺度
    df['yt'] = df['material_name'].map(lambda x: MATERIAL_PROPS.get(x, {'yt': 235.0})['yt'])
    df['deltaT'] = df['material_name'].map(lambda x: MATERIAL_PROPS.get(x, {'deltaT': 26.0})['deltaT'])

    h_mm = df['h'].values * 1000.0           # 靶板厚度: m -> mm
    d_mm = df['d'].values * 1000.0           # 破片直径: m -> mm
    Vi_ms = df['Vi'].values                  # 入射速度: m/s
    theta_deg = df['theta'].values           # 侵彻角度: degrees
    pt_g_cm3 = df['rho_t'].values / 1000.0   # 靶密度: kg/m³ -> g/cm³
    st_MPa = df['Y_t'].values / 1e6          # 靶板强度: Pa -> MPa
    yt_MPa = df['yt'].values                 # 靶板屈服强度: MPa
    deltaT_pct = df['deltaT'].values         # 延伸率: %

    # 构建 8 维输入特征矩阵 X (包含 Vi_ms)
    X = np.column_stack([h_mm, d_mm, Vi_ms, theta_deg, pt_g_cm3, st_MPa, yt_MPa, deltaT_pct])
    
    # 直接提取数据集原有的剩余速度 'Vr' 作为训练标签 y
    y = df['Vr'].values

    # 3.2 划分训练集与测试集
    full_dataset = BallisticDataset(X, y)
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3.3 编译模型与优化器
    model = FCNNNet(input_dim=8).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    # 移除 verbose=True 避免 PyTorch 新版本废弃警告
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    print(f"开始训练 FCNN 剩余速度预测模型... 训练样本数: {train_size}，验证样本数: {val_size}")
    
    best_loss = float('inf')
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
        # 验证集评估
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                preds = model(batch_x)
                val_losses.append(criterion(preds, batch_y).item())
                
        epoch_train_rmse = np.sqrt(np.mean(train_losses))
        epoch_val_rmse = np.sqrt(np.mean(val_losses))
        scheduler.step(epoch_val_rmse)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{EPOCHS}] | Train RMSE: {epoch_train_rmse:.2f} m/s | Val RMSE: {epoch_val_rmse:.2f} m/s")

        # 保存表现最优的权重
        if epoch_val_rmse < best_loss:
            best_loss = epoch_val_rmse
            torch.save(model.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'fcnn.pth'))

    print(f"\nFCNN 剩余速度模型训练完成！最优验证集 RMSE: {best_loss:.2f} m/s，已保存至: {MODEL_OUTPUT_DIR}/fcnn.pth")

if __name__ == "__main__":
    main()