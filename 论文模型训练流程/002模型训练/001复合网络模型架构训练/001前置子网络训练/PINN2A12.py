import os

# ================== 修复 OMP Error #15 的核心代码 ==================
# 必须在导入 torch 和 numpy 之前设置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# =================================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

# 设置随机种子以保证结果可复现
np.random.seed(2026)
torch.manual_seed(2026)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(2026)

# 检测计算设备 (GPU/CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# %% ================== 1. 用户输入接口 (超参数配置区) ==================
DATA_FILE = '../../000训练数据集/data_lhj_2A12.xlsx'
NUM_SAMPLES = 1188  # 截取的数据样本量
trainRatio = 0.7  # 训练集占比

# 【学习率与优化器配置】
MAX_EPOCHS = 5000  # 最大训练轮数
LR_INIT = 0.01  # 初始学习率
LR_DECAY_RATE = 0.95  # 学习率衰减率 (Gamma)
LR_DECAY_STEP = 50  # 每50代衰减一次

# 【物理约束与预热(Warm-up)机制配置】
LAMBDA_MAX = 1.0  # 物理惩罚权重上限
WARMUP_EPOCHS = 500  # 线性预热轮数

# 【辅助项配置】
ASSISTOR_INIT = 0.5
MIN_ASSISTOR = 0.02

# %% ================== 2. 数据准备与预处理 ==================
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"未找到数据集文件: {DATA_FILE}，请确保路径正确。")

df = pd.read_excel(DATA_FILE)
data = df.values

# 随机打乱数据
row_rank = np.random.permutation(data.shape[0])
data = data[row_rank, :]

# 输入输出定义
X = data[:NUM_SAMPLES, 0:3].astype(np.float32)  # [厚度, 直径, 角度(度)]
Y = data[:NUM_SAMPLES, 6:7].astype(np.float32)  # 极限穿透速度
L_assist = data[:NUM_SAMPLES, 7:8].astype(np.float32)

# 角度转换为弧度
X[:, 2] = np.radians(X[:, 2])

# 数据标准化 (Z-Score)
X_mean, X_std = X.mean(axis=0), X.std(axis=0, ddof=1)
Y_mean, Y_std = Y.mean(), Y.std(ddof=1)

X_norm = (X - X_mean) / X_std
Y_norm = (Y - Y_mean) / Y_std
L_assist_norm = (L_assist - Y_mean) / Y_std

# 划分训练测试集
num_train = int(NUM_SAMPLES * trainRatio)
indices = np.random.permutation(NUM_SAMPLES)
train_idx = indices[:num_train]
test_idx = indices[num_train:]

X_train, Y_train = X_norm[train_idx], Y_norm[train_idx]
X_test, Y_test = X_norm[test_idx], Y_norm[test_idx]

# 转换为张量
X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32, device=device)
X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
Y_test_t = torch.tensor(Y_test, dtype=torch.float32, device=device)


# %% ================== 3. PINN网络架构设计 ==================
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32),
            nn.Tanh(),
            nn.LayerNorm(32),
            nn.Linear(32, 64),
            nn.Tanh(),
            nn.LayerNorm(64),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.LayerNorm(32),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


net = PINN().to(device)

# %% ================== 4. 训练监控与优化器配置 ==================
lossTotalHistory = np.zeros(MAX_EPOCHS)
lossDataHistory = np.zeros(MAX_EPOCHS)
lossPhyHistory = np.zeros(MAX_EPOCHS)
lambdaHistory = np.zeros(MAX_EPOCHS)
test_mape_history = np.zeros(MAX_EPOCHS)

optimizer = optim.Adam(net.parameters(), lr=LR_INIT)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_DECAY_STEP, gamma=LR_DECAY_RATE)

# %% ================== 5. PINN 训练循环 ==================
print(f"正在 {device} 上启动 PINN 训练...")
start_time = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    net.train()

    # 预热机制
    currentLambda = LAMBDA_MAX * (epoch / WARMUP_EPOCHS) if epoch <= WARMUP_EPOCHS else LAMBDA_MAX
    lambdaHistory[epoch - 1] = currentLambda

    # 物理配点
    X_colloc = (torch.rand(500, 3, dtype=torch.float32, device=device) - 0.5) * 4.0
    X_colloc.requires_grad_(True)

    optimizer.zero_grad()

    # 数据损失
    Y_pred_data = net(X_train_t)
    mse_data = torch.mean((Y_pred_data - Y_train_t) ** 2)

    # 物理单调性惩罚 (Auto-Grad)
    Y_pred_colloc = net(X_colloc)
    g = torch.autograd.grad(
        outputs=Y_pred_colloc,
        inputs=X_colloc,
        grad_outputs=torch.ones_like(Y_pred_colloc),
        create_graph=True
    )[0]

    dh, dd, dtheta = g[:, 0], g[:, 1], g[:, 2]
    # 正向/负向关系约束
    physics_loss = torch.mean(torch.relu(-dh)) + torch.mean(torch.relu(dd)) + torch.mean(torch.relu(-dtheta))

    total_loss = mse_data + currentLambda * physics_loss
    total_loss.backward()

    nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
    optimizer.step()
    scheduler.step()

    lossTotalHistory[epoch - 1] = total_loss.item()
    lossDataHistory[epoch - 1] = mse_data.item()
    lossPhyHistory[epoch - 1] = physics_loss.item()

    # 计算验证集 MAPE
    net.eval()
    with torch.no_grad():
        Y_p_test = net(X_test_t).cpu().numpy()
        denorm_p = Y_p_test * Y_std + Y_mean
        denorm_t = Y_test * Y_std + Y_mean
        testMAPE = np.mean(np.abs(denorm_p - denorm_t) / denorm_t) * 100.0
        test_mape_history[epoch - 1] = testMAPE

    if epoch % 100 == 0 or epoch == 1:
        print(f"Epoch {epoch:04d} | Lambda: {currentLambda:.2f} | TestMAPE: {testMAPE:.2f}%")

print(f"训练完成！总耗时: {time.time() - start_time:.2f} 秒")
# 重新进行一次完整的模型验证，确保获得最终状态的 denorm 值
net.eval()
with torch.no_grad():
    # 处理测试集
    Y_p_test_final = net(X_test_t).cpu().numpy()
    denorm_p_test = Y_p_test_final * Y_std + Y_mean
    denorm_t_test = Y_test * Y_std + Y_mean

    # 处理训练集
    Y_p_train_final = net(X_train_t).cpu().numpy()
    denorm_p_train = Y_p_train_final * Y_std + Y_mean
    denorm_t_train = Y_train * Y_std + Y_mean

# 1. 计算 MAPE
final_train_mape = np.mean(np.abs(denorm_p_train - denorm_t_train) / denorm_t_train) * 100.0
final_test_mape = np.mean(np.abs(denorm_p_test - denorm_t_test) / denorm_t_test) * 100.0

# 2. 计算测试集 R²
ss_res = np.sum((denorm_t_test - denorm_p_test) ** 2)
ss_tot = np.sum((denorm_t_test - np.mean(denorm_t_test)) ** 2)
r2_test = 1 - (ss_res / ss_tot)

# 3. 计算测试集 RMSE
rmse_test = np.sqrt(np.mean((denorm_t_test - denorm_p_test) ** 2))

# ================= 最终性能指标打印 =================
print("\n" + "=" * 24 + " 高强钢子网络最终性能指标 " + "=" * 24)
print(f"预热期结束 Epoch : {WARMUP_EPOCHS}")
print(f"最终 物理惩罚权重: {lambdaHistory[-1]:.2f}")
print(f"训练集最终 MAPE  : {final_train_mape:.2f}%")
print(f"测试集最终 MAPE  : {final_test_mape:.2f}%")
print(f"测试集最终 R²    : {r2_test:.4f}")
print(f"测试集最终 RMSE  : {rmse_test:.4f}")
print("=" * 66 + "\n")

# %% ================== 6. 绘图产出 ==================
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 常用黑体
plt.rcParams['axes.unicode_minus'] = False

# MAPE 曲线
plt.figure(figsize=(6, 4))
plt.plot(range(MAX_EPOCHS), test_mape_history, 'r-', label='测试集 MAPE')
plt.xlabel('Epochs')
plt.ylabel('MAPE (%)')
plt.title('验证集误差收敛过程')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

# 预测 VS 真实值
plt.figure(figsize=(5, 5))
plt.scatter(denorm_t, denorm_p, alpha=0.5)
plt.plot([denorm_t.min(), denorm_t.max()], [denorm_t.min(), denorm_t.max()], 'k--')
plt.xlabel('真实速度 (m/s)')
plt.ylabel('预测速度 (m/s)')
plt.title('预测精度散点图')
plt.gca().set_aspect('equal')
plt.show()