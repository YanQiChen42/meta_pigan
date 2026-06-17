import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
import os

# 导入配置参数
from config import (
    LATENT_DIM, PHYSICAL_DIM, META_DIM, NUM_MATERIALS, 
    GENERATOR_HIDDEN_DIMS, META_PHYSICAL_FEATURES,
    TEST_CSV_PATH, LABEL_FEATURE, MATERIAL_ID_FEATURE
)

# ==========================================
# 1. 生成器类定义 (与训练时一致的改进版)
# ==========================================
class ResBlock(nn.Module):
    def __init__(self, dim, dropout_rate=0.2):
        super(ResBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dim, dim)
        )
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.activation(x + self.block(x))


class Generator(nn.Module):

    def __init__(self, latent_dim, Physical_dim, Meta_Dim, num_materials, hidden_dims=[64, 64], output_scale=1.0):
        """
        完全参考 MATLAB PINN 结构的生成器：
        - 结构: 5/22 -> 64 (Tanh) -> 64 (Tanh) -> 1 (Linear)
        - 无 BatchNorm, 无残差块, 无 Dropout
        - 使用 Tanh 激活函数
        """
        super(Generator, self).__init__()
        # 虽然 MATLAB 代码里没写缩放，但在 GAN 中，生成器通常需要输出真实的物理量级。
        # 如果训练数据 Vr 是 0~1000，这里的 output_scale 建议设为 1.0 (如果标签没归一化)
        # 或者在外部控制。
        self.output_scale = output_scale 
        
        # 1. 材料 Embedding (保持 GAN 的 Meta 特性)
        self.material_embedding = nn.Embedding(num_materials, Meta_Dim)
        
        # 2. 计算总输入维度: 噪声(10) + 物理(8) + 嵌入(4) = 22
        input_dim = latent_dim + Physical_dim + Meta_Dim
        
        # 3. 按照 MATLAB 结构构建层
        # MATLAB: fullyConnectedLayer(64) -> tanhLayer()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128), # 增加神经元数量
            nn.SiLU(),                 # 替换 Tanh
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 1)          # 输出层保持线性
        )

    def forward(self, noise, physical_condition, material_idx):
        # 提取材料特征
        meta_feat = self.material_embedding(material_idx)
        
        # 拼接所有输入 [Batch, 22]
        x = torch.cat([noise, physical_condition, meta_feat], dim=1)
        
        # 神经网络计算
        out = self.model(x)
        
        # 物理限制：残余速度 Vr 理论上不能为负。
        # 尽管 MATLAB 代码是纯线性，但在 GAN 训练中，负数会导致物理一致性评分 NaN。
        # 建议保留一个简单的 ReLU 或绝对值处理，确保物理意义。
        return torch.abs(out) * self.output_scale

# ==========================================
# 2. 加载模型函数
# ==========================================
def load_trained_generator(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Generator(
        latent_dim=LATENT_DIM, 
        Physical_dim=8, 
        Meta_Dim=4, 
        num_materials=NUM_MATERIALS, 
        hidden_dims=GENERATOR_HIDDEN_DIMS
    ).to(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"成功加载模型权重: {model_path}")
    else:
        raise FileNotFoundError(f"未找到权重文件: {model_path}")
    return model, device

# ==========================================
# 3. 核心预测与对比绘图程序
# ==========================================
def evaluate_on_test_set(model, device, test_path, preprocessor_path='min_max_values.csv'):
    # A. 加载测试数据
    df_test = pd.read_csv(test_path, encoding='utf-8-sig')
    print(f"测试集加载成功，共 {len(df_test)} 条数据。")

    # B. 加载归一化参数
    min_max_df = pd.read_csv(preprocessor_path, index_col=0)
    
    # C. 特征归一化处理
    X_raw = df_test[META_PHYSICAL_FEATURES].values
    X_norm = np.zeros_like(X_raw)
    for i, col in enumerate(META_PHYSICAL_FEATURES):
        min_v, max_v = min_max_df.loc[col, 'min'], min_max_df.loc[col, 'max']
        X_norm[:, i] = (X_raw[:, i] - min_v) / (max_v - min_v + 1e-9)
    
    # D. 准备 Tensor
    cond_tensor = torch.FloatTensor(X_norm).to(device)
    # 提取材料 ID 和 真实 Vr
    material_ids = torch.LongTensor(df_test[MATERIAL_ID_FEATURE].values).to(device)
    y_true = df_test[LABEL_FEATURE].values
    
    # E. 执行预测（支持多次噪声采样取均值以降低单次波动）
    num_samples = len(df_test)
    MULTI_SAMPLE = 1  # 对每个条件采样次数，取均值；设为1 则不做平均

    y_preds = np.zeros((num_samples, MULTI_SAMPLE), dtype=float)
    torch.manual_seed(42)
    with torch.no_grad():
        for s in range(MULTI_SAMPLE):
            noise = torch.randn(num_samples, LATENT_DIM, device=device)
            y_pred_tensor = model(noise, cond_tensor, material_ids)
            y_preds[:, s] = y_pred_tensor.cpu().numpy().flatten()

    # 均值预测
    y_pred = y_preds.mean(axis=1)

    # 输出预测统计，便于诊断（是否大量为0或数值异常）
    print(f"Prediction stats: mean={y_pred.mean():.3f}, median={np.median(y_pred):.3f}, min={y_pred.min():.3f}, max={y_pred.max():.3f}")
    zeros = (y_pred == 0).sum()
    print(f"Zero predictions: {zeros} / {len(y_pred)}")

    # F. 计算指标
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n模型评估结果:")
    print(f"R² Score: {r2:.4f}")
    print(f"RMSE: {rmse:.2f} m/s")

    # G. 绘图对比（添加回归拟合线与残差分布）
    plt.figure(figsize=(8, 6), dpi=100)

    # 绘制散点图 (不同材料用不同颜色)
    scatter = plt.scatter(y_true, y_pred, c=df_test[MATERIAL_ID_FEATURE], cmap='viridis', alpha=0.6, edgecolors='w')

    # 计算并绘制 y=x 参考线与线性回归拟合线
    lim_min = float(min(np.nanmin(y_true), np.nanmin(y_pred)))
    lim_max = float(max(np.nanmax(y_true), np.nanmax(y_pred)))
    plt.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', lw=2, label='Perfect Prediction')
    try:
        slope, intercept = np.polyfit(y_true, y_pred, 1)
        plt.plot([lim_min, lim_max], [slope * lim_min + intercept, slope * lim_max + intercept], 'b-', lw=2,
                 label=f'Linear Fit: y={slope:.2f}x+{intercept:.1f}')
    except Exception:
        slope, intercept = None, None

    plt.xlim(lim_min, lim_max)
    plt.ylim(lim_min, lim_max)
    plt.xlabel('Experimental Residual Velocity (m/s)', fontsize=12)
    plt.ylabel('Predicted Residual Velocity (m/s)', fontsize=12)
    plt.title(f'Meta-PIGAN Prediction Comparison\n(R²={r2:.3f}, RMSE={rmse:.1f})', fontsize=14)
    cbar = plt.colorbar(scatter, label='Material ID')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    # 保存主对比图
    plt.savefig('prediction_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # H. 残差分析：绘制残差直方图
    residuals = y_pred - y_true
    plt.figure(figsize=(6, 4), dpi=100)
    plt.hist(residuals, bins=40, color='#2c3e50', alpha=0.8, edgecolor='white')
    plt.axvline(np.mean(residuals), color='red', linestyle='--', lw=1.5, label=f'Mean={np.mean(residuals):.2f}')
    plt.xlabel('Prediction Residual (Predicted - Experimental) (m/s)', fontsize=11)
    plt.ylabel('Count', fontsize=11)
    plt.title('Residuals Distribution', fontsize=12)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.savefig('residuals_hist.png', dpi=300, bbox_inches='tight')
    plt.show()

    # I. 按材料分别计算 R2 以便定位问题
    print('\nPer-material evaluation:')
    for mid in sorted(df_test[MATERIAL_ID_FEATURE].unique()):
        mask = (df_test[MATERIAL_ID_FEATURE] == mid)
        if mask.sum() >= 2:
            r2_m = r2_score(y_true[mask], y_pred[mask])
            rmse_m = np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
            print(f" Material {mid}: samples={mask.sum()}  R²={r2_m:.3f}  RMSE={rmse_m:.2f}")

    # 将结果保存为 CSV 方便后续查看
    df_results = df_test.copy()
    df_results['Vr_Predicted'] = y_pred
    df_results['Residual'] = residuals
    df_results['AbsError'] = np.abs(residuals)
    df_results.to_csv('test_results_comparison.csv', index=False, encoding='utf-8-sig')
    print("\n详细预测结果已保存至: test_results_comparison.csv")

# ==========================================
# 4. 执行脚本
# ==========================================
if __name__ == "__main__":
    # 模型权重路径
    MODEL_PATH = './saved_models/meta_pigan_g.pth'
    
    try:
        # 1. 加载模型
        gen_model, dev = load_trained_generator(MODEL_PATH)
        
        # 2. 在测试集上评估 (确保 config.py 中的 TEST_CSV_PATH 正确)
        evaluate_on_test_set(gen_model, dev, TEST_CSV_PATH)
        
    except Exception as e:
        print(f"程序运行出错: {e}")