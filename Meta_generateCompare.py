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
# 1. 生成器类定义 (必须与训练时一致)
# ==========================================
class Generator(nn.Module):
    def __init__(self, latent_dim, Physical_dim, Meta_Dim, num_materials, hidden_dims, output_scale=1.0):
        super(Generator, self).__init__()
        self.output_scale = output_scale
        self.material_embedding = nn.Embedding(num_materials, Meta_Dim)
        
        layers = []
        input_dim = latent_dim + Physical_dim + Meta_Dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3)
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.ReLU()) # 强制使输出 Vr >= 0
        self.model = nn.Sequential(*layers)

    def forward(self, noise, physical_condition, material_idx):
        meta_feat = self.material_embedding(material_idx)
        x = torch.cat([noise, physical_condition, meta_feat], dim=1)
        return self.model(x) * self.output_scale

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
    
    # E. 执行预测
    num_samples = len(df_test)
    # 为了减少生成器随机噪声带来的波动，我们可以取多次预测的平均值，或者固定噪声
    torch.manual_seed(42) 
    noise = torch.randn(num_samples, LATENT_DIM, device=device)
    
    with torch.no_grad():
        y_pred_tensor = model(noise, cond_tensor, material_ids)
        y_pred = y_pred_tensor.cpu().numpy().flatten()

    # F. 计算指标
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n模型评估结果:")
    print(f"R² Score: {r2:.4f}")
    print(f"RMSE: {rmse:.2f} m/s")

    # G. 绘图对比
    plt.figure(figsize=(8, 6), dpi=100)
    
    # 绘制散点图 (不同材料用不同颜色)
    scatter = plt.scatter(y_true, y_pred, c=df_test[MATERIAL_ID_FEATURE], cmap='viridis', alpha=0.6, edgecolors='w')
    
    # 绘制 y=x 参考线
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([0, max_val], [0, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Experimental Residual Velocity (m/s)', fontsize=12)
    plt.ylabel('Predicted Residual Velocity (m/s)', fontsize=12)
    plt.title(f'Meta-PIGAN Prediction Comparison\n(R²={r2:.3f}, RMSE={rmse:.1f})', fontsize=14)
    plt.colorbar(scatter, label='Material ID')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # 保存结果
    plt.savefig('prediction_comparison.png')
    plt.show()

    # 将结果保存为 CSV 方便后续查看
    df_results = df_test.copy()
    df_results['Vr_Predicted'] = y_pred
    df_results['Error'] = np.abs(y_pred - y_true)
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