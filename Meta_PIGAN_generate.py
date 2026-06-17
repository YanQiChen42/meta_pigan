import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os

# 导入你之前的配置参数，确保一致
from config import (
    LATENT_DIM, PHYSICAL_DIM, META_DIM, NUM_MATERIALS, 
    GENERATOR_HIDDEN_DIMS, META_PHYSICAL_FEATURES
)

# ==========================================
# 1. 必须重新定义生成器类 (结构需与训练时完全一致)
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
        self.model = nn.Sequential(*layers) *1000

    def forward(self, noise, physical_condition, material_idx):
        meta_feat = self.material_embedding(material_idx)
        x = torch.cat([noise, physical_condition, meta_feat], dim=1)
        return self.model(x) * self.output_scale

# ==========================================
# 2. 加载模型函数
# ==========================================
def load_trained_generator(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 初始化模型结构
    # 注意：这里的参数必须和 config.py 里训练时的一模一样
    model = Generator(
        latent_dim=LATENT_DIM, 
        Physical_dim=8, 
        Meta_Dim=4, 
        num_materials=NUM_MATERIALS, 
        hidden_dims=GENERATOR_HIDDEN_DIMS
    ).to(device)
    
    # 加载权重
    if os.path.exists(model_path):
        # map_location 确保了即使在 CPU 上也能加载 GPU 训练的模型
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval() # 切换到评估模式（关闭 Dropout 和 BatchNorm）
        print(f"成功加载模型权重: {model_path}")
    else:
        raise FileNotFoundError(f"未找到权重文件: {model_path}")
        
    return model, device

# ==========================================
# 3. 使用模型进行预测 (生成数据)
# ==========================================
def predict_vr(model, device, physical_conditions, material_id, preprocessor_path='min_max_values.csv'):
    """
    physical_conditions: 原始物理参数 [N, 8] 的 DataFrame 或 Numpy
    material_id: 目标材料索引 (整数)
    """
    # 1. 加载归一化参数 (min-max)
    # 因为模型是在归一化数据上训练的，推理前必须对输入进行同样的归一化
    min_max_df = pd.read_csv(preprocessor_path, index_col=0)  # 假设第一列是特征名称，已经设置为索引
    
    # 归一化输入
    norm_conditions = []
    for i, col in enumerate(META_PHYSICAL_FEATURES):
        min_val = min_max_df.loc[col, 'min']
        max_val = min_max_df.loc[col, 'max']
        val = (physical_conditions[:, i] - min_val) / (max_val - min_val + 1e-9)
        norm_conditions.append(val)
    
    norm_conditions = np.array(norm_conditions).T
    
    # 2. 转换为 Tensor
    cond_tensor = torch.FloatTensor(norm_conditions).to(device)
    num_samples = cond_tensor.size(0)
    
    # 3. 准备噪声和材料 ID
    noise = torch.randn(num_samples, LATENT_DIM, device=device)
    m_idx = torch.full((num_samples,), material_id, dtype=torch.long).to(device)
    
    # 4. 推理
    with torch.no_grad():
        fake_vr = model(noise, cond_tensor, m_idx)
    
    return fake_vr.cpu().numpy()

# ==========================================
# 4. 主程序：演示如何使用
# ==========================================
if __name__ == "__main__":
    # 权重路径
    MODEL_PATH = './saved_models/meta_pigan_g.pth'
    
    # 加载模型
    generator, device = load_trained_generator(MODEL_PATH)
    
    # 构造一个测试工况 (例如：d=0.01, h=0.005, Vi=800, rho_t=7850, Y_t=450e6, rho_p=17700, Y_p=1100e6, theta=0)
    test_case = np.array([[0.01, 0.010, 800.0, 7850.0, 450e6, 17700.0, 1100e6, 0.0]])
    
    # 预测材料 ID 为 2 (高碳钢) 的残余速度
    vr_pred = predict_vr(generator, device, test_case, material_id=2)
    
    print("-" * 30)
    print(f"输入工况: {test_case}")
    print(f"预测残余速度 Vr: {vr_pred[0][0]:.2f} m/s")