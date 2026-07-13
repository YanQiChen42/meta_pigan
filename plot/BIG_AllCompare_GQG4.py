import os
# 【解决 OpenMP 冲突报错，防止多重初始化导致绘图时程序崩溃强退】
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================================
# 1. 基础配置与设备选择
# =====================================================================
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUTPUT_DIR = './结果文件/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 物理模型特征列
PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
LABEL_FEATURE = 'Vr'
LATENT_DIM = 10
META_EMBED_DIM = 4

# 支持的模型选择
selected_models = ['本文模型', '传统FCNN模型', '陈志斌公式*', 'Cui公式*', '张健公式*']

# =====================================================================
# 2. 神经网络类定义 (与训练脚本保持完全一致)
# =====================================================================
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


class MetaEmbeddingLearner(nn.Module):
    def __init__(self, embed_dim=4):
        super(MetaEmbeddingLearner, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, embed_dim)
        )
        
    def forward(self, physical_condition):
        meta_features = physical_condition[:, 3:5] # rho_t (3) 与 Y_t (4)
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


class FCNNNet(nn.Module):
    def __init__(self, input_dim=8):  # 需与训练脚本 train_fcnn.py 保持完全一致
        super(FCNNNet, self).__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),  # 自动归一化层
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.ReLU()                   # 物理零边界截断
        )
        
    def forward(self, x):
        return self.net(x)

# =====================================================================
# 3. 经验公式函数定义 (输出 V50)
# =====================================================================
def gqg_demaer_modified(h, d, pp, theta, demaer_vars):
    h_dm = h / 100.0
    d_dm = d / 100.0
    mp = np.pi * (d_dm / 10.0)**3 * pp * 1000.0 / 6.0
    v50 = demaer_vars['a1'] * (d_dm**0.75) * (h_dm**0.7) / (np.sqrt(mp) * np.cos(np.radians(theta)))
    return v50

def gqg_cuixinyu_modified(h, d, pp, pt, sp, st, theta, cuixinyu_vars):
    h_dm = h / 100.0
    d_dm = d / 100.0
    mp = np.pi * (d_dm / 10.0)**3 * pp * 1000.0 / 6.0
    term1 = (pp / pt)**cuixinyu_vars['a2']
    term2 = (sp / st)**cuixinyu_vars['a3']
    v50 = cuixinyu_vars['a1'] * term1 * term2 * (d_dm**0.75) * (h_dm**0.7) / (np.sqrt(mp) * np.cos(np.radians(theta)))
    return v50

def gqg_zhangjian_modified(h, d, pp, pt, sp, st, theta, zhangjian_vars):
    sec_theta = 1.0 / np.cos(np.radians(theta))
    ratio = h / d
    if ratio < 1.0:
        v50 = (zhangjian_vars['a1_1'] * (ratio**zhangjian_vars['a2_1']) * 
               ((pt/pp)**zhangjian_vars['a3_1']) * ((st/sp)**zhangjian_vars['a4_1']) * 
               (sec_theta**zhangjian_vars['a5_1']))
    else:
        v50 = (zhangjian_vars['a1_2'] * (ratio**zhangjian_vars['a2_2']) * 
               ((pt/pp)**zhangjian_vars['a3_2']) * ((st/sp)**zhangjian_vars['a4_2']) * 
               (sec_theta**zhangjian_vars['a5_2']))
    return v50

def gqg_chenzhibin_modified(h, d, pp, pt, st, theta, chenzhibin_vars):
    v50 = (chenzhibin_vars['a1'] * (h**chenzhibin_vars['a2']) * (st**chenzhibin_vars['a3']) * 
           (pt**chenzhibin_vars['a4']) * (d**chenzhibin_vars['a5']) * (pp**chenzhibin_vars['a6']) * 
           (np.cos(np.radians(theta))**chenzhibin_vars['a7']))
    return v50

def gqg_zhangjian(h, d, pp, pt, sp, st, theta):
    sec_theta = 1.0 / np.cos(np.radians(theta))
    v50 = 1006.4354 * ((h/d)**0.7594) * ((pt/pp)**0.57954) * ((st/sp)**-0.13900) * (sec_theta**0.94092)
    return v50

def gqg_cuixinyu(h, d, pp, pt, sp, st, theta):
    h_dm = h / 100.0
    d_dm = d / 100.0
    mp = np.pi * (d_dm / 10.0)**3 * pp * 1000.0 / 6.0
    v50 = 1040.0 * ((pp/pt)**0.5) * ((sp/st)**-0.15) * (d_dm**0.75) * (h_dm**0.7) / (np.sqrt(mp) * np.cos(np.radians(theta)))
    return v50

def gqg_chenzhibin(h, d, pp, pt, st, theta):
    v50 = 750.0 * (h**0.8) * (st**0.25) * (pt**0.15) * (d**-0.45) * (pp**-0.12) * (np.cos(np.radians(theta))**-0.6)
    return v50

# =====================================================================
# 4. 关键物理计算与转换函数 (解析求解剩余速度)
# =====================================================================
def calculate_xie_zhangjian_universal(diameter, h, theta_deg, Vi, material_name, 
                                     rho_t, sig_st, rho_p=17700.0, sig_sp=955e6):
    """
    基于张健公式的通用生成函数 (真值求解器)
    """
    d = max(float(diameter), 1e-7)
    h_val = float(h)
    theta_rad = np.radians(theta_deg)
    
    cos_val = np.cos(theta_rad)
    sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
    h_d_ratio = h_val / d

    coeffs = {
        '22SiMn2TiB': [1006.4354, 0.7594, 0.57954, -0.13900, 0.94092],
        'Q345E':      [1043.1937, 0.74948, 0.60382, -0.16073, 0.96081],
        'Q235A':      [1078.9612, 0.87047, 0.63779, -0.09968, 0.77184],
        '2A12':       [1026.2234, 0.76218, 0.58868, -0.12750, 0.89527],
        '2pi_Armor':  [1053.2306, 1.16890, 0.61260, 5.47e-05, 0.95967]
    }
    
    a = coeffs.get(material_name, coeffs['Q235A'])
    term_mat = ((rho_t / rho_p)**a[2]) * ((sig_st / sig_sp)**a[3])
    v50 = a[0] * (h_d_ratio**a[1]) * term_mat * (sec_theta**a[4])

    m_p = (np.pi * d**3 / 6.0) * rho_p
    m_plug = (np.pi * d**2 / 4.0) * (h_val * sec_theta) * rho_t
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        Vr = mass_ratio * np.sqrt(np.maximum(Vi**2 - v50**2, 0.0))
    else:
        Vr = 0.0

    return float(v50), float(Vr)


def convert_v50_to_vr(v50_arr, h_arr, d_arr, theta_arr, pt_arr, pp_arr, Vi_arr, material_names):
    """
    根据给出的 Lambert-Jonas 理论计算公式将预测 V50 转换为预测剩余速度 Vr
    """
    N = len(v50_arr)
    vr_arr = np.zeros(N)
    for i in range(N):
        d_m = d_arr[i] / 1000.0
        h_m = h_arr[i] / 1000.0
        theta_rad = np.radians(theta_arr[i])
        cos_val = np.cos(theta_rad)
        sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
        
        m_p = (np.pi * d_m**3 / 6.0) * (pp_arr[i] * 1000.0)
        m_plug = (np.pi * d_m**2 / 4.0) * (h_m * sec_theta) * (pt_arr[i] * 1000.0)
        mass_ratio = m_p / (m_p + m_plug)
        
        Vi = Vi_arr[i]
        v50 = v50_arr[i]
        if Vi > v50:
            vr_arr[i] = mass_ratio * np.sqrt(np.maximum(Vi**2 - v50**2, 0.0))
        else:
            vr_arr[i] = 0.0
    return vr_arr


def predict_v50_with_meta_cgan(G, preprocessor, h_arr, d_arr, theta_arr, pt_arr, st_arr, pp_arr, sp_arr, device):
    """
    利用 Meta-PI-CGAN 在无偏噪声下反向并行二分搜索求解高精度的 V50 
    """
    G.eval()
    N = len(h_arr)
    low = np.ones(N) * 50.0
    high = np.ones(N) * 2500.0
    
    d_m = d_arr / 1000.0
    h_m = h_arr / 1000.0
    rho_t = pt_arr * 1000.0
    Y_t = st_arr * 1e6
    rho_p = pp_arr * 1000.0
    Y_p = sp_arr * 1e6

    base_cond = np.zeros((N, len(PHYSICAL_FEATURES)))
    base_cond[:, 0] = d_m
    base_cond[:, 1] = h_m
    base_cond[:, 3] = rho_t
    base_cond[:, 4] = Y_t
    base_cond[:, 5] = rho_p
    base_cond[:, 6] = Y_p
    base_cond[:, 7] = theta_arr

    with torch.no_grad():
        for _ in range(12):
            mid = (low + high) / 2.0
            current_cond = base_cond.copy()
            current_cond[:, 2] = mid  
            
            df_temp = pd.DataFrame(current_cond, columns=PHYSICAL_FEATURES)
            norm_tensor = preprocessor.transform(df_temp).to(device)
            
            noise = torch.zeros((N, LATENT_DIM), device=device)
            pred_vr = G(noise, norm_tensor).cpu().numpy().flatten()
            
            penetrated = pred_vr > 1.0
            high = np.where(penetrated, mid, high)
            low = np.where(~penetrated, mid, low)
            
    return (low + high) / 2.0


def predict_v50_with_fcnn(FCNN, h_arr, d_arr, theta_arr, pt_arr, st_arr, yt_arr, deltaT_arr, device):
    """
    传统 FCNN 模型二分查找反向求解 V50 
    """
    FCNN.eval()
    N = len(h_arr)
    low = np.ones(N) * 50.0
    high = np.ones(N) * 2500.0

    with torch.no_grad():
        for _ in range(12):
            mid = (low + high) / 2.0
            x_fcnn_np = np.column_stack([h_arr, d_arr, mid, theta_arr, pt_arr, st_arr, yt_arr, deltaT_arr])
            x_fcnn_tensor = torch.FloatTensor(x_fcnn_np).to(device)
            
            pred_vr = FCNN(x_fcnn_tensor).cpu().numpy().flatten()
            
            penetrated = pred_vr > 1.0
            high = np.where(penetrated, mid, high)
            low = np.where(~penetrated, mid, low)
            
    return (low + high) / 2.0

# =====================================================================
# 5. 主程序运行流程
# =====================================================================
def main():
    # 5.1 硬编码经验公式拟合参数
    var_demaer = {'a1': 1514.1}
    var_cuixinyu = {'a1': 2496.3, 'a2': -0.5219, 'a3': 0.1178}
    var_zhangjian = {
        'a1_1': 938.2019, 'a1_2': 1057.5,
        'a2_1': 0.6617,   'a2_2': 1.2259,
        'a3_1': 0.5297,   'a3_2': 0.6333,
        'a4_1': -0.0561,  'a4_2': -0.0207,
        'a5_1': 0.8297,   'a5_2': 0.8495
    }
    var_chenzhibin = {
        'a1': 5000.0, 'a2': 1.0793, 'a3': 0.0183, 'a4': 0.8360,
        'a5': -1.1991, 'a6': -1.2634, 'a7': -0.8301
    }

    # =====================================================================
    # 5.2 自主选取并生成 50 组高强钢关键几何与材料物性参数 (不从验证集 Excel 导入)
    # =====================================================================
    print("正在自主选取并生成 50 组高强钢物性与穿透几何参数...")
    np.random.seed(SEED)
    N_samples = 50
    
    # 5.2.1 自主构建高强钢实验几何参量
    gqg_d = np.random.uniform(6.0, 11.0, N_samples)      # 弹丸/破片直径 d (单位：mm)
    gqg_h = np.random.uniform(4.0, 16.0, N_samples)      # 靶板厚度 h (单位：mm)
    gqg_theta = np.random.uniform(0.0, 45.0, N_samples)  # 着靶侵彻角度 theta (单位：degrees)
    
    # 5.2.2 自主构建固定物理属性参量 (针对超高强钢 22SiMn2TiB 靶板)
    material_names = ['22SiMn2TiB'] * N_samples
    gqg_pp = np.ones(N_samples) * 17.7                   # 破片密度 (单位：g/cm3)
    gqg_pt = np.ones(N_samples) * 7.78                   # 靶板密度 (单位：g/cm3)
    gqg_sp = np.ones(N_samples) * 955.0                  # 破片极限强度 (单位：MPa)
    gqg_st = np.ones(N_samples) * 1540.9                 # 靶板极限强度 (单位：MPa)
    gqg_yp = np.ones(N_samples) * 900.0                  # 破片屈服强度 (单位：MPa)
    gqg_yt = np.ones(N_samples) * 1200.0                 # 靶板屈服强度 (单位：MPa)
    gqg_deltaT = np.ones(N_samples) * 11.0               # 靶板材料延伸率 (单位：%)

    # 5.2.3 依据公式在弹道极限附近采样入射着速 Vi
    # 为保证验证工况符合真实打靶场景（既有击穿也有不击穿），先基于通用公式求解 V50 基准
    gqg_v50 = np.zeros(N_samples)
    gqg_vi = np.zeros(N_samples)
    gqg_vr_true = np.zeros(N_samples)
    
    for i in range(N_samples):
        diameter_m = gqg_d[i] / 1000.0
        h_m = gqg_h[i] / 1000.0
        theta_val = gqg_theta[i]
        rho_t_kg = gqg_pt[i] * 1000.0
        sig_st_pa = gqg_st[i] * 1e6
        rho_p_kg = gqg_pp[i] * 1000.0
        sig_sp_pa = gqg_sp[i] * 1e6
        
        # 解析计算弹道极限 V50 基准
        v50_calc, _ = calculate_xie_zhangjian_universal(
            diameter=diameter_m, h=h_m, theta_deg=theta_val, Vi=0.0,
            material_name=material_names[i], rho_t=rho_t_kg, sig_st=sig_st_pa,
            rho_p=rho_p_kg, sig_sp=sig_sp_pa
        )
        gqg_v50[i] = v50_calc
        
        # 在 V50 上下合理浮动采样入射速度 Vi，以保证有穿透与不穿透工况
        vi_val = v50_calc + np.random.uniform(-100.0, 400.0)
        vi_val = max(vi_val, 300.0)
        gqg_vi[i] = vi_val
        
        # 5.2.4 使用您给出的 calculate_xie_zhangjian_universal 物理公式解析求解剩余速度真值 Vr_true
        _, vr_calc = calculate_xie_zhangjian_universal(
            diameter=diameter_m, h=h_m, theta_deg=theta_val, Vi=vi_val,
            material_name=material_names[i], rho_t=rho_t_kg, sig_st=sig_st_pa,
            rho_p=rho_p_kg, sig_sp=sig_sp_pa
        )
        gqg_vr_true[i] = vr_calc

    # 5.3 获取训练时的数据归一化器区间
    train_dataset_file = os.path.join('GeneratedData', 'ballistic_dataset.csv')
    if not os.path.exists(train_dataset_file):
        print("未检测到预生成的数据集文件，正在自动运行物理公式初始化...")
        from pi_cgan_meta import generate_dataset_file
        df_train = generate_dataset_file(1000)
    else:
        df_train = pd.read_csv(train_dataset_file, encoding='utf-8-sig')
        
    preprocessor = DataPreprocessor()
    preprocessor.fit(df_train, PHYSICAL_FEATURES, LABEL_FEATURE)

    # 5.4 加载训练好的 Meta-PI-CGAN 神经网络
    G = Generator(LATENT_DIM, len(PHYSICAL_FEATURES), META_EMBED_DIM).to(DEVICE)
    g_path = os.path.join('SavedModels', 'meta_pi_cgan_g.pth')
    if os.path.exists(g_path):
        G.load_state_dict(torch.load(g_path, map_location=DEVICE))
        print(f"成功加载 Meta-PI-CGAN 神经网络生成器: {g_path}")
    else:
        print(f"警告: 未发现权重文件 {g_path}，将采用未训练模型。")

    # 5.5 加载 FCNN 模型
    FCNN = FCNNNet(input_dim=8).to(DEVICE)
    fcnn_path = os.path.join('SavedModels', 'fcnn.pth')
    if os.path.exists(fcnn_path):
        FCNN.load_state_dict(torch.load(fcnn_path, map_location=DEVICE))
        print(f"成功加载传统 FCNN 神经网络 (剩余速度版本): {fcnn_path}")
    else:
        print(f"提示: 未发现传统 FCNN 权重 {fcnn_path}。将采用随机初始化网络。")

    # =====================================================================
    # 6. 计算各模型的预测结果 (先二分查找精确 V50，再换算物理对齐的剩余速度)
    # =====================================================================
    pre_all = {}

    # 1) 本文 Meta-PI-CGAN 预测值 (先高精度求得 V50，再换算为物理 Vr)
    pred_v50_pinn = predict_v50_with_meta_cgan(
        G, preprocessor, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_st, gqg_pp, gqg_sp, DEVICE
    )
    pre_all['pinn'] = convert_v50_to_vr(pred_v50_pinn, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    # 2) 传统 FCNN 预测值 (先高精度求得 V50，再换算为物理 Vr)
    pred_v50_fcnn = predict_v50_with_fcnn(
        FCNN, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_st, gqg_yt, gqg_deltaT, DEVICE
    )
    pre_all['fcnn'] = convert_v50_to_vr(pred_v50_fcnn, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    # 3) 经验公式预测 (先求得 V50 预测值，再物理换算得到预测的 Vr)
    pred_v50_demaer = np.array([gqg_demaer_modified(gqg_h[i], gqg_d[i], gqg_pp[i], gqg_theta[i], var_demaer) for i in range(N_samples)])
    pre_all['demaer'] = convert_v50_to_vr(pred_v50_demaer, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    pred_v50_zhangjian = np.array([gqg_zhangjian(gqg_h[i], gqg_d[i], gqg_pp[i]*1000.0, gqg_pt[i]*1000.0, gqg_sp[i], gqg_st[i], gqg_theta[i]) for i in range(N_samples)])
    pre_all['zhangjian'] = convert_v50_to_vr(pred_v50_zhangjian, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    pred_v50_zhangjian_mod = np.array([gqg_zhangjian_modified(gqg_h[i], gqg_d[i], gqg_pp[i]*1000.0, gqg_pt[i]*1000.0, gqg_sp[i], gqg_st[i], gqg_theta[i], var_zhangjian) for i in range(N_samples)])
    pre_all['zhangjian_modified'] = convert_v50_to_vr(pred_v50_zhangjian_mod, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    pred_v50_cuixinyu = np.array([gqg_cuixinyu(gqg_h[i], gqg_d[i], gqg_pp[i]*1000.0, gqg_pt[i]*1000.0, gqg_sp[i], gqg_st[i], gqg_theta[i]) for i in range(N_samples)])
    pre_all['cuixinyu'] = convert_v50_to_vr(pred_v50_cuixinyu, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    pred_v50_cuixinyu_mod = np.array([gqg_cuixinyu_modified(gqg_h[i], gqg_d[i], gqg_pp[i], gqg_pt[i], gqg_sp[i], gqg_st[i], gqg_theta[i], var_cuixinyu) for i in range(N_samples)])
    pre_all['cuixinyu_modified'] = convert_v50_to_vr(pred_v50_cuixinyu_mod, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    pred_v50_chenzhibin = np.array([gqg_chenzhibin(gqg_h[i], gqg_d[i], gqg_pp[i]*1000.0, gqg_pt[i]*1000.0, gqg_st[i], gqg_theta[i]) for i in range(N_samples)])
    pre_all['chenzhibin'] = convert_v50_to_vr(pred_v50_chenzhibin, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    pred_v50_chenzhibin_mod = np.array([gqg_chenzhibin_modified(gqg_h[i], gqg_d[i], gqg_pp[i], gqg_pt[i], gqg_st[i], gqg_theta[i], var_chenzhibin) for i in range(N_samples)])
    pre_all['chenzhibin_modified'] = convert_v50_to_vr(pred_v50_chenzhibin_mod, gqg_h, gqg_d, gqg_theta, gqg_pt, gqg_pp, gqg_vi, material_names)

    # =====================================================================
    # 7. 映射定义与误差指标评估 (针对剩余速度 Vr)
    # =====================================================================
    model_mappings = {
        '本文模型': 'pinn',
        '传统FCNN模型': 'fcnn',
        '陈志斌公式(原)': 'chenzhibin',
        '陈志斌公式*': 'chenzhibin_modified',
        'Cui公式(原)': 'cuixinyu',
        'Cui公式*': 'cuixinyu_modified',
        '张健公式(原)': 'zhangjian',
        '张健公式*': 'zhangjian_modified',
        'De Marre公式*': 'demaer'
    }

    true_v = gqg_vr_true
    results_records = []
    
    print('\n' + '='*20 + ' 所有模型精度指标 (自选高强钢工况 - 剩余速度 Vr) ' + '='*20)
    print(f"{'模型名称':<22} | {'MAPE (%)':<10} | {'Max RE (%)':<12} | {'R²':<8}")
    print('-'*65)
    
    # 过滤出实验真实 Vr > 1 m/s 的穿透有效样本计算相对误差，避免未穿透的 0 值导致除以零错误
    mask_nonzero = true_v > 1.0
    
    for display_name, field in model_mappings.items():
        pred_v = pre_all[field]
        
        # 指标计算
        if np.any(mask_nonzero):
            mape = np.mean(np.abs((pred_v[mask_nonzero] - true_v[mask_nonzero]) / true_v[mask_nonzero])) * 100.0
            max_re = np.max(np.abs((pred_v[mask_nonzero] - true_v[mask_nonzero]) / true_v[mask_nonzero])) * 100.0
        else:
            mape = 0.0
            max_re = 0.0
            
        ss_res = np.sum((pred_v - true_v)**2)
        ss_tot = np.sum((true_v - np.mean(true_v))**2)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        
        print(f"{display_name:<22} | {mape:<10.2f} | {max_re:<12.2f} | {r2:<8.4f}")
        results_records.append({
            'Model': display_name,
            'MAPE_percent': mape,
            'Max_RE_percent': max_re,
            'R_squared': r2
        })
        
    df_metrics = pd.DataFrame(results_records)
    csv_path = os.path.join(OUTPUT_DIR, '大论文_高强钢模型精度指标汇总.csv')
    df_metrics.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n>>> 全部模型精度指标已保存至: {csv_path}")

    # =====================================================================
    # 8. 累积误差图绘制模块
    # =====================================================================
    plt.rcParams['font.sans-serif'] = ['STSong', 'SimHei', 'Arial']  # 中文支持
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'

    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=300)

    colors10 = [
        (0.84, 0.36, 0.31),  # 红色系
        (0.12, 0.47, 0.71),  # 深蓝系
        (0.30, 0.69, 0.29),  # 绿色系
        (0.93, 0.69, 0.13),  # 橙黄色系
        (0.49, 0.18, 0.56),  # 紫色系
        (0.65, 0.34, 0.16),  # 棕色
        (0.97, 0.51, 0.75),  # 粉红
        (0.47, 0.62, 0.80),  # 天蓝
        (0.60, 0.60, 0.60),  # 灰色
        (0.55, 0.64, 0.25)   # 橄榄绿
    ]
    line_styles10 = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']
    line_widths10 = [2.5, 2.0, 1.8, 1.8, 1.5, 2.0, 1.8, 1.5, 1.5, 1.5]

    origin_dict = {}

    for idx, display_name in enumerate(selected_models):
        if display_name not in model_mappings:
            continue
        field = model_mappings[display_name]
        pred_v = pre_all[field]
        
        # 只取穿透有效样本计算相对误差分布曲线
        rel_err = np.abs((pred_v[mask_nonzero] - true_v[mask_nonzero]) / true_v[mask_nonzero]) * 100.0
        sorted_err = np.sort(rel_err)
        n_samples = len(sorted_err)
        cum_percent = (np.arange(1, n_samples + 1) / n_samples) * 100.0
        
        x_plot = np.concatenate([[0.0], sorted_err, [100.0]])
        y_plot = np.concatenate([[0.0], cum_percent, [100.0]])
        
        color_idx = idx % len(colors10)
        ax.plot(
            x_plot, y_plot,
            color=colors10[color_idx],
            linestyle=line_styles10[color_idx],
            linewidth=line_widths10[color_idx],
            label=display_name
        )
        
        # 插值生成平滑的数据点，方便直接导入 Origin 绘图
        x_interp = np.linspace(0, 30, 200)
        y_interp = np.interp(x_interp, x_plot, y_plot)
        origin_dict[f'{display_name}_Threshold_X'] = x_interp
        origin_dict[f'{display_name}_CumulativePercent_Y'] = y_interp

    ax.set_xlabel('相对误差阈值 / %', fontsize=10.5, fontproperties='SimSun')
    ax.set_ylabel('样本累计占比 / %', fontsize=10.5, fontproperties='SimSun')
    ax.legend(loc='lower right', frameon=True, edgecolor='#e0e0e0', fontsize=9)
    ax.set_xlim([0, 30])
    ax.set_ylim([0, 105])
    ax.grid(True, linestyle=':', alpha=0.5)
    
    # 导出矢量 PDF 图
    pdf_path = os.path.join(OUTPUT_DIR, '高强钢累积误差分布图.pdf')
    plt.tight_layout()
    plt.savefig(pdf_path, format='pdf', dpi=300)
    print(f">>> 累积误差分布图已导出至: {pdf_path}")
    
    # 导出 CSV 供 Origin 使用
    df_origin = pd.DataFrame(origin_dict)
    origin_csv_path = os.path.join(OUTPUT_DIR, '大论文_高强钢选中模型累计误差数据.csv')
    df_origin.to_csv(origin_csv_path, index=False, encoding='utf-8-sig')
    print(f">>> 选中模型 Origin 绘图数据已保存至: {origin_csv_path}")

    plt.show()

if __name__ == "__main__":
    main()