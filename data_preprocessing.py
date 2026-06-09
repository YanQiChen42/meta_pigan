# data_preprocessing.py

import pandas as pd
import torch
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader

class DataPreprocessor:
    """
    针对 Meta-PIGAN 优化的高级预处理器
    支持：
    1. 物理特征的 Min-Max 归一化。
    2. 材料 ID (Meta-index) 的保持。
    3. 靶后速度 (Vr) 的归一化与反归一化。
    4. 缺失值 (NaN) 的中位数自动填充。
    """

    def __init__(self, min_max_path='min_max_values.csv'):
        """
        初始化预处理器。
        Args:
            min_max_path: 保存/读取归一化参数的 CSV 路径。
        """
        self.min_max_path = min_max_path
        self.min_values = None
        self.max_values = None
        self.median_values = None
        self.feature_cols = None
        self.label_col = None

    def fit(self, data, feature_cols, label_col):
        """
        计算归一化参数，只基于训练集以防止数据泄露。
        
        Args:
            data: 训练集 DataFrame (包含物理特征和标签)
            feature_cols: 需要归一化的 8 个物理特征列名列表
            label_col: 标签列名 (如 'Vr')
        """
        self.feature_cols = feature_cols
        self.label_col = label_col
        
        # 提取需要数值处理的列（物理特征 + 标签）
        numeric_cols = feature_cols + [label_col]
        
        # 尝试将相关列转换为数值类型（将无法转换的值变为 NaN）
        numeric_data = data[numeric_cols].apply(pd.to_numeric, errors='coerce')

        # ===== 1. 计算中位数用于填充 NaN =====
        self.median_values = numeric_data.median(skipna=True)
        # 极端情况处理：如果某列全是 NaN，填充为 0
        if self.median_values.isnull().any():
            self.median_values = self.median_values.fillna(0)

        # ===== 2. 填充后计算 Min/Max =====
        filled_data = numeric_data.fillna(self.median_values)
        self.min_values = filled_data.min(axis=0)
        self.max_values = filled_data.max(axis=0)

        # ===== 3. 保存参数至本地 =====
        params_df = pd.DataFrame({
            'min': self.min_values,
            'max': self.max_values,
            'median': self.median_values
        })
        params_df.to_csv(self.min_max_path, index=True, encoding='utf-8-sig')
        print(f"数据统计特征已保存至: {self.min_max_path}")

    def transform(self, data):
        """
        执行归一化转换。
        返回：物理特征的归一化 Tensor。
        """
        if self.min_values is None:
            if not self.load_min_max():
                raise ValueError("未找到归一化参数，请先调用 fit()。")

        # 提取物理特征并填充缺失值
        features = data[self.feature_cols].copy()
        features = features.fillna(self.median_values[self.feature_cols])

        # 执行 Min-Max 归一化
        features_norm = pd.DataFrame(index=features.index)
        for col in self.feature_cols:
            min_val = self.min_values[col]
            max_val = self.max_values[col]
            denominator = max_val - min_val

            if denominator < 1e-8:
                # 避免常数列导致除以零
                features_norm[col] = 0.0
            else:
                features_norm[col] = (features[col] - min_val) / denominator

        return torch.tensor(features_norm.values, dtype=torch.float)

    def load_min_max(self):
        """从本地加载参数文件"""
        if not os.path.exists(self.min_max_path):
            print(f"警告：未找到文件 {self.min_max_path}")
            return False

        params_df = pd.read_csv(self.min_max_path, index_col=0, encoding='utf-8-sig')
        self.min_values = params_df['min']
        self.max_values = params_df['max']
        self.median_values = params_df['median']
        # 自动推断特征列名（排除 Vr 标签）
        self.feature_cols = [c for c in self.min_values.index if c != 'Vr']
        return True

    def inverse_transform(self, normalized_value, column_name='Vr'):
        """
        将归一化后的 [0, 1] 结果还原回原始物理单位。
        """
        if self.min_values is None:
            self.load_min_max()
            
        min_val = self.min_values[column_name]
        max_val = self.max_values[column_name]
        return normalized_value * (max_val - min_val) + min_val


# ==========================================
# 辅助类与函数
# ==========================================

class MetaPenetrationDataset(Dataset):
    """适配 Meta 架构的 PyTorch Dataset"""
    def __init__(self, features, labels, material_idxs):
        self.features = features   # 已经是 Tensor
        self.labels = labels       # 已经是 Tensor (batch, 1)
        self.material_idxs = material_idxs # 已经是 Tensor (Long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.material_idxs[idx]


def load_raw_csv(path, encoding='utf-8-sig'):
    """读取 CSV，处理可能的编码和数据类型问题"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在: {path}")
    return pd.read_csv(path, encoding=encoding)


def create_meta_dataloaders(bundle, batch_size=64, shuffle=True):
    """
    从数据包创建 DataLoader。
    bundle: (feat_tensor, label_tensor, meta_tensor)
    """
    dataset = MetaPenetrationDataset(*bundle)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def preprocess_meta_pipeline(phys_path, real_path, feature_cols, label_col, material_id_col, batch_size=64):
    """
    完整的数据预处理管道。
    """
    # 1. 加载原始数据
    df_phys = load_raw_csv(phys_path)
    df_real = load_raw_csv(real_path)
    
    # 2. 合并以计算归一化基准（确保物理尺度统一）
    df_all = pd.concat([df_phys, df_real], axis=0)
    
    # 3. 初始化并拟合预处理器
    preprocessor = DataPreprocessor()
    preprocessor.fit(df_all, feature_cols, label_col)
    
    # 4. 辅助函数：将 DataFrame 转换为 Tensor 元组 (Bundle)
    def df_to_bundle(df):
        feat_tensor = preprocessor.transform(df)
        # 确保标签为数值类型，无法转换的使用训练时的中位数填充
        labels = pd.to_numeric(df[label_col], errors='coerce').fillna(preprocessor.median_values[label_col]).astype(float).values
        label_tensor = torch.tensor(labels, dtype=torch.float).view(-1, 1)
        # 确保 material id 为整数（无法转换的填 0）
        meta_vals = pd.to_numeric(df[material_id_col], errors='coerce').fillna(0).astype(int).values
        meta_tensor = torch.tensor(meta_vals, dtype=torch.long)
        return (feat_tensor, label_tensor, meta_tensor)

    # 5. 打包
    # 阶段1需要的混合数据 (随机打乱)
    df_combined = pd.concat([df_phys, df_real], axis=0).sample(frac=1).reset_index(drop=True)
    combined_bundle = df_to_bundle(df_combined)
    
    # 阶段2需要的纯实验数据
    real_bundle = df_to_bundle(df_real)
    
    print("数据预处理流水线执行完毕。")
    return combined_bundle, real_bundle, preprocessor


if __name__ == "__main__":
    # 测试代码
    PHYS_COLS = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
    
    # 假设文件已存在
    # combined, real, prep = preprocess_meta_pipeline(
    #     'multi_material_physics_dataset.csv', 
    #     'train_data1.csv', 
    #     PHYS_COLS, 'Vr', 'material_id'
    # )