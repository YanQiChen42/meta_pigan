# train.py
import os
import pickle
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from physics_model import MatlabPhysicsEngine

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
TOTAL_EPOCHS = 3000
BATCH_SIZE = 1024 * 6
LATENT_DIM = 10
META_EMBED_DIM = 4

LEARNING_RATE_G = 1e-3
LEARNING_RATE_D = 4e-4
LAMBDA_PHYSICS = 2.5
MODEL_OUTPUT_DIR = 'SavedModels/cpu_wjx'
PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
LABEL_FEATURE = 'Vr'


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


# =====================================================================
# 神经网络结构定义 (Meta-CGAN)
# =====================================================================
class MetaEmbeddingLearner(nn.Module):
    def __init__(self, embed_dim=4):
        super(MetaEmbeddingLearner, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, embed_dim)
        )
        
    def forward(self, physical_condition):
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
# 基于原生 Python 公式的物理损失惩罚计算 (弃用插值)
# =====================================================================
def compute_formula_physics_loss_batch(phys_cond_tensor, material_idxs, preprocessor, engine):
    device = phys_cond_tensor.device
    cond_np = phys_cond_tensor.detach().cpu().numpy()
    mat_ids = material_idxs.detach().cpu().numpy()
    
    # 反归一化
    real_features = np.zeros_like(cond_np)
    for i, fname in enumerate(PHYSICAL_FEATURES):
        min_val = preprocessor.min_values[fname]
        max_val = preprocessor.max_values[fname]
        real_features[:, i] = cond_np[:, i] * (max_val - min_val) + min_val

    theoretical_vrs = []
    for i in range(len(cond_np)):
        d, h, vi, _, _, rho_p, _, theta = real_features[i]
        # 直接使用物理模型对象动态计算理论穿透速度 Vr
        _, vr = engine.calculate_vr(int(mat_ids[i]), d, h, theta, vi, rho_p)
        theoretical_vrs.append(vr)

    return torch.tensor(theoretical_vrs, dtype=torch.float32, device=device).view(-1, 1)


# =====================================================================
# 主训练过程
# =====================================================================
def train_meta_pi_cgan(feat_t, lab_t, meta_t, preprocessor):
    device = torch.device(DEVICE)
    engine = MatlabPhysicsEngine()  # 实例化原生公式引擎
    
    dataset = PenetrationDataset(feat_t, lab_t, meta_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    G = Generator(LATENT_DIM, len(PHYSICAL_FEATURES), META_EMBED_DIM).to(device)
    D = Discriminator(len(PHYSICAL_FEATURES), META_EMBED_DIM).to(device)

    optimizer_G = optim.Adam(G.parameters(), lr=LEARNING_RATE_G, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=LEARNING_RATE_D, betas=(0.5, 0.999))
    
    criterion_gan = nn.BCELoss()
    criterion_physics = nn.L1Loss()
    history = []

    print("=" * 50 + "\n开始基于原生公式约束的 Meta PI-CGAN 训练...\n" + "=" * 50)
    for epoch in range(1, TOTAL_EPOCHS + 1):
        d_losses, g_losses, physics_losses = [], [], []

        for real_phys_cond, real_vr, m_idx in loader:
            batch_sz = real_phys_cond.size(0)
            real_phys_cond = real_phys_cond.to(device)
            real_vr = real_vr.to(device)
            m_idx = m_idx.to(device)

            real_label = torch.FloatTensor(batch_sz, 1).uniform_(0.9, 1.0).to(device)
            fake_label = torch.FloatTensor(batch_sz, 1).uniform_(0.0, 0.1).to(device)

            # 优化 D
            optimizer_D.zero_grad()
            d_real_out = D(real_phys_cond, real_vr)
            
            noise = torch.randn(batch_sz, LATENT_DIM, device=device)
            fake_vr = G(noise, real_phys_cond)
            d_fake_out = D(real_phys_cond, fake_vr.detach())
            
            d_loss = criterion_gan(d_real_out, real_label) + criterion_gan(d_fake_out, fake_label)
            d_loss.backward()
            optimizer_D.step()

            # 优化 G (使用实时计算的原生公式损失作为物理约束)
            optimizer_G.zero_grad()
            d_fake_out_for_g = D(real_phys_cond, fake_vr)
            g_adv_loss = criterion_gan(d_fake_out_for_g, real_label)
            
            # 使用实时公式解进行损失强加
            vr_theoretical = compute_formula_physics_loss_batch(real_phys_cond, m_idx, preprocessor, engine)
            g_phys_loss = criterion_physics(fake_vr / 3000.0, vr_theoretical / 3000.0)
            
            g_loss = g_adv_loss + LAMBDA_PHYSICS * g_phys_loss
            g_loss.backward()
            optimizer_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            physics_losses.append(g_phys_loss.item() * 3000.0)

        history.append({
            'epoch': epoch,
            'd_loss': float(np.mean(d_losses)),
            'g_loss': float(np.mean(g_losses)),
            'physics_err': float(np.mean(physics_losses))
        })

        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{TOTAL_EPOCHS}] | D Loss: {np.mean(d_losses):.4f} | "
                  f"G Loss: {np.mean(g_losses):.4f} | Formula Physics Error: {np.mean(physics_losses):.2f} m/s")

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    pd.DataFrame(history).to_csv(os.path.join(MODEL_OUTPUT_DIR, 'training_history.csv'), index=False)
    torch.save(G.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pi_cgan_g.pth'))
    torch.save(D.state_dict(), os.path.join(MODEL_OUTPUT_DIR, 'meta_pi_cgan_d.pth'))
    
    with open(os.path.join(MODEL_OUTPUT_DIR, 'preprocessor.pkl'), 'wb') as f:
        pickle.dump(preprocessor, f)


if __name__ == "__main__":
    dataset_file = 'GeneratedData/ballistic_dataset.csv'
    if not os.path.exists(dataset_file):
        print("[Error] 未找到训练数据文件，请先执行 data_generator.py。")
    else:
        df = pd.read_csv(dataset_file).sample(frac=1, random_state=SEED).reset_index(drop=True)
        preprocessor = DataPreprocessor()
        preprocessor.fit(df, PHYSICAL_FEATURES, LABEL_FEATURE)

        feat_tensor = preprocessor.transform(df)
        label_tensor = torch.tensor(df[LABEL_FEATURE].values, dtype=torch.float).view(-1, 1)
        meta_tensor = torch.tensor(df['material_id'].values, dtype=torch.long)

        train_meta_pi_cgan(feat_tensor, label_tensor, meta_tensor, preprocessor)