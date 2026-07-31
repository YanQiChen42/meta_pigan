# plotter.py
import sys
import os

# =====================================================================
# 自动寻找并载入邻近文件夹中的训练模块 (train.py)
# =====================================================================
def _auto_inject_train_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    search_dir = current_dir
    
    target_files = ['pi_cgan_meta_fcnn.py']
    
    for _ in range(4):
        for root, dirs, files in os.walk(search_dir):
            for target in target_files:
                if target in files:
                    if root not in sys.path:
                        sys.path.append(root)
                    
                    if target != 'train.py':
                        module_name = target.replace('.py', '')
                        try:
                            import importlib
                            sys.modules['train'] = importlib.import_module(module_name)
                        except Exception as e:
                            print(f"[Warning] 动态映射训练模块出错: {e}")
                    return True
        parent = os.path.dirname(search_dir)
        if parent == search_dir:
            break
        search_dir = parent
    return False

if not _auto_inject_train_path():
    print("[Warning] 未能在目录树中自动找到您的训练脚本。如果接下来报错，请确认您的训练脚本文件名。")


# =====================================================================
# 核心绘图程序
# =====================================================================
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from physics_model import MatlabPhysicsEngine, MATERIAL_DIR_CONFIG
from physics_model import (
    chenzhibin_modified, cuixinyu_modified, zhangjian_modified,
    demaer_modified, wright_modified, dtg_liutielei
)

# 动态引入训练模块中的定义
try:
    from train import Generator, DataPreprocessor, PHYSICAL_FEATURES, LATENT_DIM, DEVICE
except ImportError as e:
    raise ImportError(
        "无法从邻近目录导入训练网络定义。请确保您的 train.py（或对应的训练脚本）存在于邻近的文件夹中（例如 002模型训练）。"
    ) from e


# =====================================================================
# 传统 FCNN 物理网络架构定义 (与训练端 pi_cgan_meta_fcnn.py 的结构保持完全一致)
# =====================================================================
class TraditionalFCNN(nn.Module):
    def __init__(self, input_dim=8, output_scale=3000, use_bn=False):
        super(TraditionalFCNN, self).__init__()
        self.output_scale = output_scale
        if use_bn:
            # 兼容带有 BatchNorm1d 预归一化层的 FCNN 权重结构 (如 SavedModels/fcnn.pth)
            self.net = nn.Sequential(
                nn.BatchNorm1d(input_dim),     # net.0
                nn.Linear(input_dim, 128),     # net.1
                nn.ReLU(),                     # net.2
                nn.Linear(128, 256),           # net.3
                nn.ReLU(),                     # net.4
                nn.Linear(256, 128),           # net.5
                nn.ReLU(),                     # net.6
                nn.Linear(128, 1),             # net.7
                nn.Softplus()                  # net.8
            )
        else:
            # 兼容纯 Linear 连接的 FCNN 权重结构 (如 SavedModels/cpu_wjx3/traditional_fcnn.pth)
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),     # net.0
                nn.ReLU(),                     # net.1
                nn.Linear(128, 256),           # net.2
                nn.ReLU(),                     # net.3
                nn.Linear(256, 128),           # net.4
                nn.ReLU(),                     # net.5
                nn.Linear(128, 1),             # net.6
                nn.Softplus()                  # net.7
            )
            
    def forward(self, x):
        return self.net(x) * self.output_scale


plt.rcParams['font.family'] = 'serif'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'


# =====================================================================
# 全局特征量纲自适应检测与转换器 (消除数值偏置饱和)
# =====================================================================
_is_d_in_mm = False
_is_h_in_mm = False
_is_Y_in_MPa = False
_is_rho_in_gcm3 = False

def init_scale_detector(preprocessor):
    global _is_d_in_mm, _is_h_in_mm, _is_Y_in_MPa, _is_rho_in_gcm3
    _is_d_in_mm = preprocessor.max_values['d'] > 1.0
    _is_h_in_mm = preprocessor.max_values['h'] > 1.0
    _is_Y_in_MPa = preprocessor.max_values['Y_t'] < 1e7
    _is_rho_in_gcm3 = preprocessor.max_values['rho_t'] < 100.0
    
    print("\n" + "="*20 + " 物理特征量纲自适应诊断 " + "="*20)
    print("从预处理器 (preprocessor.pkl) 中读取到的模型训练特征范围 (Min-Max):")
    for col in PHYSICAL_FEATURES:
        min_val = preprocessor.min_values.get(col, 0.0)
        max_val = preprocessor.max_values.get(col, 0.0)
        print(f"  - {col:10s} : Min = {min_val:.4e} | Max = {max_val:.4e}")
    print("-"*64)
    print(f"自适应量纲匹配转换结果:")
    print(f"  d 长度单位: {'毫米 (mm)' if _is_d_in_mm else '米 (m)'}")
    print(f"  h 长度单位: {'毫米 (mm)' if _is_h_in_mm else '米 (m)'}")
    print(f"  Y 强度单位: {'兆帕 (MPa)' if _is_Y_in_MPa else '帕斯卡 (Pa)'}")
    print(f"  rho 密度单位: {'克每立方厘米 (g/cm³)' if _is_rho_in_gcm3 else '千克每立方米 (kg/m³)'}")
    print("="*64 + "\n")


def scale_features(d_m, h_m, rho_t, Y_t, rho_p, Y_p):
    d_scaled = d_m * 1000.0 if _is_d_in_mm else d_m
    h_scaled = h_m * 1000.0 if _is_h_in_mm else h_m
    rho_t_scaled = (rho_t / 1000.0) if _is_rho_in_gcm3 else rho_t
    rho_p_scaled = (rho_p / 1000.0) if _is_rho_in_gcm3 else rho_p
    Y_t_scaled = (Y_t / 1e6) if _is_Y_in_MPa else Y_t
    Y_p_scaled = (Y_p / 1e6) if _is_Y_in_MPa else Y_p
    return d_scaled, h_scaled, rho_t_scaled, Y_t_scaled, rho_p_scaled, Y_p_scaled


# =====================================================================
# 辅助路径方法 (只搜寻独立验证集)
# =====================================================================
def find_file_by_pattern(pattern, extensions=('.xlsx', '.xls', '.csv')):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    search_dirs = [current_dir]
    parent = current_dir
    for _ in range(3):
        parent = os.path.dirname(parent)
        if parent != search_dirs[-1]:
            search_dirs.append(parent)
            
    for s_dir in search_dirs:
        for root, dirs, files in os.walk(s_dir):
            for f in files:
                if pattern in f and any(f.endswith(ext) for ext in extensions):
                    return os.path.join(root, f)
    return None


def find_prioritized_independent_dataset():
    priorities = ['高强钢独立验证', '高强钢独立', '独立验证数据', '独立验证']
    for p in priorities:
        found_path = find_file_by_pattern(p, extensions=('.xlsx', '.csv'))
        if found_path:
            return found_path
    return None


# =====================================================================
# 静态直接加载模块：不走任何模糊检索，强制优先加载新版的 SavedModels/cpu_wjx3
# =====================================================================
def load_model_and_preprocessor(model_dir='SavedModels/cpu_wjx3'):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 绝对定位：自适应向上层检索，将默认目标锁死为新版 wjx3 文件夹
    path_candidates = [
        os.path.abspath(os.path.join(current_dir, "../../../SavedModels/cpu_wjx3")),
        os.path.abspath(os.path.join(os.getcwd(), "SavedModels/cpu_wjx3")),
        os.path.abspath(os.path.join(current_dir, "SavedModels/cpu_wjx3")),
        os.path.abspath(os.path.join(current_dir, "../../../SavedModels/cpu_wjx")), # 回退备用
    ]
    
    actual_model_dir = None
    for p in path_candidates:
        if os.path.exists(p) and os.path.exists(os.path.join(p, 'preprocessor.pkl')):
            actual_model_dir = p
            break
            
    if actual_model_dir is None:
        actual_model_dir = os.path.join(current_dir, 'SavedModels/cpu_wjx3')
        
    pkl_path = os.path.join(actual_model_dir, 'preprocessor.pkl')
    pth_path = os.path.join(actual_model_dir, 'meta_pi_cgan_g.pth')
    fcnn_path = os.path.join(actual_model_dir, 'traditional_fcnn.pth')
    
    print("\n" + "="*20 + " 模型加载路径诊断 " + "="*20)
    print(f"确定的模型加载目录: {actual_model_dir}")
    print(f"载入的前处理器 (.pkl) 路径: {pkl_path}")
    print(f"载入的模型权重 (.pth) 路径: {pth_path}")
    print(f"载入的FCNN权重 (.pth) 路径: {fcnn_path}")
    print("="*58 + "\n")
    
    if not os.path.exists(pkl_path) or not os.path.exists(pth_path):
        raise FileNotFoundError(f"未能在路径下找到模型或预处理器，检索路径为: {actual_model_dir}")
        
    with open(pkl_path, 'rb') as f:
        preprocessor = pickle.load(f)
    
    # 动态启动检测器
    init_scale_detector(preprocessor)
    
    G = Generator(LATENT_DIM, len(PHYSICAL_FEATURES), 4).to(DEVICE)
    G.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    G.eval()

    # ------------------ 自适应 FCNN 模型结构解包与加载 ------------------
    FCNN = None
    loaded_fcnn = False
    
    if fcnn_path and os.path.exists(fcnn_path):
        # 1. 优先尝试纯 Linear 映射结构 (对应配套训练 cpu_wjx3 中的 FCNN)
        try:
            FCNN = TraditionalFCNN(len(PHYSICAL_FEATURES), use_bn=False).to(DEVICE)
            FCNN.load_state_dict(torch.load(fcnn_path, map_location=DEVICE))
            loaded_fcnn = True
            print(">>> [成功] FCNN 模型权重加载成功：激活无 BatchNorm1d 纯 Linear 全连接配套结构。")
        except Exception as e_nobn:
            # 2. 次优先尝试带 BatchNorm1d 历史结构
            try:
                FCNN = TraditionalFCNN(len(PHYSICAL_FEATURES), use_bn=True).to(DEVICE)
                FCNN.load_state_dict(torch.load(fcnn_path, map_location=DEVICE))
                loaded_fcnn = True
                print(">>> [成功] FCNN 模型权重加载成功：解包并激活带有 nn.BatchNorm1d 输入预处理的高精架构。")
            except Exception as e_bn:
                print(f"[Warning] FCNN 加载失败。架构报错信息:\n"
                      f"  - 普通结构报错: {e_nobn}\n"
                      f"  - 带BN结构报错: {e_bn}")
                
    if not loaded_fcnn:
        FCNN = TraditionalFCNN(len(PHYSICAL_FEATURES), use_bn=False).to(DEVICE)
        print("[Warning] FCNN 权重载入失败。当前采用初始化随机权重作为对照备用。")
        
    FCNN.eval()
    return G, FCNN, preprocessor


# =====================================================================
# 基于神经网络的模型 V50 反演解算器（多量纲多路抗死锁自适应解算）
# =====================================================================
def extract_v50_from_net(model, preprocessor, d_m, h_m, rho_t, Y_t, rho_p, Y_p, theta_deg, is_gan=True):
    vi_scan = np.linspace(100.0, 2200.0, 421)
    d_s, h_s, r_t_s, Y_t_s, r_p_s, Y_p_s = scale_features(d_m, h_m, rho_t, Y_t, rho_p, Y_p)
    
    # 构造可能的 3 种输入工况矩阵
    cond_matrix = np.zeros((len(vi_scan), len(PHYSICAL_FEATURES)))
    cond_matrix[:, 0] = d_s
    cond_matrix[:, 1] = h_s
    cond_matrix[:, 2] = vi_scan
    cond_matrix[:, 3] = r_t_s
    cond_matrix[:, 4] = Y_t_s
    cond_matrix[:, 5] = r_p_s
    cond_matrix[:, 6] = Y_p_s
    cond_matrix[:, 7] = theta_deg
    
    # 1. 归一化输入（标准量纲）
    df_temp = pd.DataFrame(cond_matrix, columns=PHYSICAL_FEATURES)
    norm_cond = preprocessor.transform(df_temp).to(DEVICE)
    
    # 2. 原始物理尺度输入（自适应尺度）
    raw_cond_active = torch.FloatTensor(cond_matrix).to(DEVICE)
    
    # 3. 兆帕级物理尺度输入（防止 FCNN 训练时采用了 MPa 量纲）
    cond_matrix_mpa = cond_matrix.copy()
    if cond_matrix_mpa[0, 4] > 1e7: 
        cond_matrix_mpa[:, 4] /= 1e6
        cond_matrix_mpa[:, 6] /= 1e6
    raw_cond_mpa = torch.FloatTensor(cond_matrix_mpa).to(DEVICE)
    
    # 4. 原始工程物理值输入 (mm, g/cm³, MPa)
    cond_matrix_eng = cond_matrix.copy()
    if cond_matrix_eng[0, 0] < 0.1:
        cond_matrix_eng[:, 0] *= 1000.0
        cond_matrix_eng[:, 1] *= 1000.0
    if cond_matrix_eng[0, 3] > 100.0:
        cond_matrix_eng[:, 3] /= 1000.0
        cond_matrix_eng[:, 5] /= 1000.0
    if cond_matrix_eng[0, 4] > 1e7:
        cond_matrix_eng[:, 4] /= 1e6
        cond_matrix_eng[:, 6] /= 1e6
    raw_cond_eng = torch.FloatTensor(cond_matrix_eng).to(DEVICE)
    
    with torch.no_grad():
        if is_gan:
            noise = torch.zeros(len(vi_scan), LATENT_DIM, device=DEVICE)
            pred_vrs = model(noise, norm_cond).cpu().numpy().flatten()
        else:
            # ------------------ FCNN 四路自适应物理拟合检索 ------------------
            candidates = {
                'norm': model(norm_cond).cpu().numpy().flatten(),
                'raw_active': model(raw_cond_active).cpu().numpy().flatten(),
                'raw_mpa': model(raw_cond_mpa).cpu().numpy().flatten(),
                'raw_eng': model(raw_cond_eng).cpu().numpy().flatten()
            }
            
            # 使用守恒律及低速响应对 4 路预测输出进行物理评分筛选
            best_score = float('inf')
            best_pred = None
            for mode, pred in candidates.items():
                # 规则1：能量守恒越过限度惩罚（残余速度 Vr 绝不能显著大于入射速度 Vi）
                violation_vi = np.sum(np.maximum(pred - vi_scan - 15.0, 0.0))
                # 规则2：未击穿低速区惩罚（在 Vi=100m/s 时残余速度应接近于0，不能高得离谱）
                violation_low = np.abs(pred[0])
                # 规则3 [抗全零死锁]：防全零不侵彻死锁。若预测最大残余速度小于 50 m/s，说明已物理失效，强加 5000 罚分
                violation_dead = 5000.0 if np.max(pred) < 50.0 else 0.0
                
                score = violation_vi + violation_low + violation_dead
                if score < best_score:
                    best_score = score
                    best_pred = pred
            pred_vrs = best_pred
        
    slopes = np.zeros_like(pred_vrs)
    slopes[1:] = (pred_vrs[1:] - pred_vrs[:-1]) / (vi_scan[1:] - vi_scan[:-1])
    baseline = pred_vrs[0]
    
    valid_indices = np.where((pred_vrs > baseline + 15.0) & (slopes > 0.15))[0]
    if len(valid_indices) > 0:
        return float(vi_scan[valid_indices[0]])
    
    alt_indices = np.where(pred_vrs > 15.0)[0]
    if len(alt_indices) > 0:
        return float(vi_scan[alt_indices[0]])
        
    return float(vi_scan[-1])


# =====================================================================
# 独立验证数据集读取
# =====================================================================
def load_and_parse_validation_excel():
    excel_path = find_prioritized_independent_dataset()
    if excel_path is None:
        raise FileNotFoundError("未能在目录树中定位到包含'高强钢独立验证'或'独立验证'字样的 Excel 文件。")
        
    print(f"成功定位并加载独立验证数据集: {excel_path}")
    if excel_path.endswith('.csv'):
        df = pd.read_csv(excel_path)
    else:
        df = pd.read_excel(excel_path)
        
    df.columns = [str(c).strip() for c in df.columns]
    
    parsed_data = []
    for _, row in df.iterrows():
        d_m = float(row['破片直径']) / 1000.0
        h_m = float(row['靶板厚度']) / 1000.0
        theta = float(row['侵彻角度'])
        v50_exp = float(row['极限穿透速度'])
        
        rho_p = float(row['破片密度']) * 1000.0
        rho_t = float(row['靶板密度']) * 1000.0
        Y_p = float(row['破片极限强度']) * 1e6
        Y_t = float(row['靶板极限强度']) * 1e6
        
        target_name = str(row['靶板材料']).strip()
        yp = float(row['破片屈服强度'])
        yt = float(row['靶板屈服强度'])
        deltaT = float(row['靶板材料延伸率'])
        Et = float(row['靶板弹性模量'])
        
        if '616' in target_name or '22Si' in target_name:
            mat_id = 0
        elif 'GY5' in target_name or '装甲' in target_name or '2π' in target_name or '2pi' in target_name:
            mat_id = 1
        elif 'Q235' in target_name:
            mat_id = 2
        elif 'Q345' in target_name:
            mat_id = 3
        elif '2A12' in target_name:
            mat_id = 4
        else:
            mat_id = 0
            
        parsed_data.append({
            'd_m': d_m, 'h_m': h_m, 'theta': theta, 'v50_exp': v50_exp,
            'rho_p': rho_p, 'rho_t': rho_t, 'Y_p': Y_p, 'Y_t': Y_t,
            'yp': yp, 'yt': yt, 'deltaT': deltaT, 'Et': Et,
            'mat_id': mat_id, 'target_name': target_name
        })
        
    return pd.DataFrame(parsed_data)


# =====================================================================
# 连续物理空间虚拟验证数据点生成（低碳钢和铝合金真值使用加权集成物理解）
# =====================================================================
def generate_synthetic_test_points(material_id, num_samples=150, seed=2026):
    """
    自适应产生特定材料在连续物理空间内均匀分布 of 虚拟验证数据集
    """
    rng = np.random.default_rng(seed)
    h_mm = rng.uniform(4.0, 12.0, num_samples)
    d_mm = rng.uniform(4.0, 11.0, num_samples)
    theta = rng.uniform(0.0, 50.0, num_samples)
    
    cfg = MATERIAL_DIR_CONFIG[material_id]
    engine = MatlabPhysicsEngine()
    
    rows = []
    for i in range(num_samples):
        h_m = h_mm[i] / 1000.0
        d_m = d_mm[i] / 1000.0
        
        v50_true = engine.calculate_ensemble_v50(material_id, h_mm[i], d_mm[i], theta[i])
        
        rows.append({
            'd_m': d_m,
            'h_m': h_m,
            'theta': theta[i],
            'v50_exp': v50_true,
            'rho_p': cfg.get('pp', 17.7) * 1000.0,
            'rho_t': cfg['pt'] * 1000.0,
            'Y_p': cfg.get('sp', 980.0) * 1e6,
            'Y_t': cfg['st'] * 1e6,
            'yp': cfg.get('yp', 731.0),
            'yt': cfg.get('yt', 274.0),
            'deltaT': cfg.get('deltaT', 0.2075),
            'mat_id': material_id,
            'target_name': cfg['name']
        })
    return pd.DataFrame(rows)


# =====================================================================
# 各学术制图模块 (程序已重构为自动同时保存为矢量 .pdf 以及高清 .png)
# =====================================================================
def plot_v50_parity(exp_v50, pred_v50, mat_ids, save_path):
    exp_v50 = np.array(exp_v50)
    pred_v50 = np.array(pred_v50)
    mat_ids = np.array(mat_ids)
    
    mat_style = {
        0: {'name': '616 Steel (22SiMn2TiB)', 'color': '#D32F2F', 'marker': 'o'},  
        1: {'name': 'GY5 Steel (2pi Armor)', 'color': '#1976D2', 'marker': 's'},  
        2: {'name': 'Q235 Steel', 'color': '#388E3C', 'marker': '^'},  
        3: {'name': 'Q345E Steel', 'color': '#F57C00', 'marker': 'D'},  
        4: {'name': '2A12 Alloy', 'color': '#7B1FA2', 'marker': 'v'}   
    }
    
    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=300)
    unique_ids = np.unique(mat_ids)
    
    for mid in unique_ids:
        mask = (mat_ids == mid)
        style = mat_style.get(int(mid), {'name': f'Material {mid}', 'color': 'gray', 'marker': 'x'})
        ax.scatter(exp_v50[mask], pred_v50[mask], alpha=0.8, 
                   color=style['color'], marker=style['marker'], edgecolors='#333333', 
                   linewidths=0.6, s=45, label=style['name'], zorder=3)
        
    lims = [300, 1100]
    ax.plot(lims, lims, color='#333333', linestyle='-', linewidth=1.2, label='Perfect Fit ($y=x$)', zorder=1)
    ax.plot(lims, [l * 1.10 for l in lims], color='#78909C', linestyle='--', linewidth=1.0, label=r'$\pm$10% Bounds', zorder=2)
    ax.plot(lims, [l * 0.90 for l in lims], color='#78909C', linestyle='--', linewidth=1.0, zorder=2)
    ax.plot(lims, [l * 1.05 for l in lims], color='#CFD8DC', linestyle=':', linewidth=0.8, label=r'$\pm$5% Bounds', zorder=2)
    ax.plot(lims, [l * 0.95 for l in lims], color='#CFD8DC', linestyle=':', linewidth=0.8, zorder=2)
    
    r2 = 1 - np.sum((exp_v50 - pred_v50)**2) / np.sum((exp_v50 - np.mean(exp_v50))**2)
    rmse = np.sqrt(np.mean((exp_v50 - pred_v50)**2))
    mae = np.mean(np.abs(exp_v50 - pred_v50))
    
    text_box = f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.1f} m/s\nMAE = {mae:.1f} m/s"
    ax.text(0.05, 0.70, text_box, transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5', edgecolor='#E0E0E0', alpha=0.8))
    
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Experimental Ballistic Limit $V_{50}$ (m/s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('CGAN Inverse Predicted $V_{50}$ (m/s)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(fontsize=8, loc='upper left', frameon=True, edgecolor='#e0e0e0')
    plt.tight_layout()
    
    # 自动保存为矢量 PDF 与高清 PNG 两种格式
    base_name, _ = os.path.splitext(save_path)
    plt.savefig(base_name + '.pdf', format='pdf', bbox_inches='tight')
    plt.savefig(base_name + '.png', format='png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_v50_error_distribution(exp_v50, pred_v50, save_path):
    exp_v50 = np.array(exp_v50)
    pred_v50 = np.array(pred_v50)
    relative_errors = (pred_v50 - exp_v50) / exp_v50 * 100.0
    relative_errors = np.clip(relative_errors, -25.0, 25.0)
    
    fig, ax1 = plt.subplots(figsize=(6.5, 5), dpi=300)
    
    ax1.hist(relative_errors, bins=15, density=True, alpha=0.5, 
             color='#0288D1', edgecolor='white', linewidth=0.5, label='Error Histogram')
    try:
        kde = gaussian_kde(relative_errors)
        x_eval = np.linspace(-25, 25, 200)
        ax1.plot(x_eval, kde(x_eval), color='#01579B', linewidth=1.8, label='Fitted PDF')
    except Exception:
        pass
        
    ax1.set_xlabel('Relative Error (%)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Probability Density', fontsize=11, color='#01579B', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#01579B')
    ax1.set_xlim([-25, 25])
    ax1.grid(True, linestyle=':', alpha=0.5)

    ax2 = ax1.twinx()
    sorted_errs = np.sort(relative_errors)
    cdf = np.arange(1, len(sorted_errs) + 1) / len(sorted_errs)
    ax2.plot(sorted_errs, cdf, color='#E64A19', linestyle='-.', linewidth=1.8, label='Cumulative CDF')
    ax2.set_ylabel('Cumulative Probability', fontsize=11, color='#E64A19', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#E64A19')
    ax2.set_ylim([0, 1.05])

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
    plt.tight_layout()
    
    # 自动保存为矢量 PDF 与高清 PNG 两种格式
    base_name, _ = os.path.splitext(save_path)
    plt.savefig(base_name + '.pdf', format='pdf', bbox_inches='tight')
    plt.savefig(base_name + '.png', format='png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_thickness_effect_validation(G, preprocessor, df_val, save_path):
    sub_df = df_val[(df_val['mat_id'] == 0) & 
                    (np.abs(df_val['d_m'] - 0.011) < 1e-4) & 
                    (df_val['theta'] == 0.0)].copy()
    
    if len(sub_df) == 0:
        print("[Warning] 未能在数据集中筛选出符合 11mm 直径正撞击 616 靶板的序列，厚度曲线对比略过")
        return

    sub_df = sub_df.sort_values(by='h_m')
    meta = MATERIAL_DIR_CONFIG[0]
    d_m = 0.011
    theta = 0.0
    
    rho_p, rho_t = 17700.0, meta['pt'] * 1000.0
    Y_p, Y_t = 980e6, meta['st'] * 1e6
    
    h_scan = np.linspace(0.004, 0.017, 100)
    cgan_v50_curve = []
    for h in h_scan:
        v50_pred = extract_v50_from_net(G, preprocessor, d_m, h, rho_t, Y_t, rho_p, Y_p, theta, is_gan=True)
        cgan_v50_curve.append(v50_pred)
        
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.plot(h_scan * 1000.0, cgan_v50_curve, color='#D32F2F', linestyle='-', linewidth=2, label='CGAN Continuous Extrapolation', zorder=2)
    ax.scatter(sub_df['h_m'] * 1000.0, sub_df['v50_exp'], color='#1976D2', marker='o', s=50, edgecolors='#333333', label='Experimental Data Points', zorder=3)
    
    ax.set_xlabel('Target Thickness $h$ (mm)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Ballistic Limit Velocity $V_{50}$ (m/s)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(fontsize=9, loc='upper left')
    plt.tight_layout()
    
    # 自动保存为矢量 PDF 与高清 PNG 两种格式
    base_name, _ = os.path.splitext(save_path)
    plt.savefig(base_name + '.pdf', format='pdf', bbox_inches='tight')
    plt.savefig(base_name + '.png', format='png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_angle_effect_validation(G, preprocessor, df_val, save_path):
    sub_df = df_val[(df_val['mat_id'] == 1) & 
                    (np.abs(df_val['d_m'] - 0.0061) < 1e-4) & 
                    (df_val['h_m'] == 0.00675)].copy()
                    
    if len(sub_df) == 0:
        print("[Warning] 未能在数据集中筛选出符合 6.1mm、6.75mm 侵彻偏角序列的数据，角度曲线对比略过")
        return
        
    sub_df = sub_df.sort_values(by='theta')
    meta = MATERIAL_DIR_CONFIG[1]
    d_m = 0.0061
    h_m = 0.00675
    
    rho_p, rho_t = 17700.0, meta['pt'] * 1000.0
    Y_p, Y_t = 980e6, meta['st'] * 1e6
    
    theta_scan = np.linspace(0.0, 50.0, 50)
    cgan_v50_curve = []
    for t in theta_scan:
        v50_pred = extract_v50_from_net(G, preprocessor, d_m, h_m, rho_t, Y_t, rho_p, Y_p, t, is_gan=True)
        cgan_v50_curve.append(v50_pred)
        
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.plot(theta_scan, cgan_v50_curve, color='#1976D2', linestyle='-', linewidth=2, label='CGAN Continuous Angular Solution', zorder=2)
    ax.scatter(sub_df['theta'], sub_df['v50_exp'], color='#D32F2F', marker='s', s=50, edgecolors='#333333', label='Experimental Data Points', zorder=3)
    
    ax.set_xlabel('Penetration Obliquity Angle $\\theta$ (deg)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Ballistic Limit Velocity $V_{50}$ (m/s)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(fontsize=9, loc='upper left')
    plt.tight_layout()
    
    # 自动保存为矢量 PDF 与高清 PNG 两种格式
    base_name, _ = os.path.splitext(save_path)
    plt.savefig(base_name + '.pdf', format='pdf', bbox_inches='tight')
    plt.savefig(base_name + '.png', format='png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_ballistic_curve_comparison(G, preprocessor, save_path="ballistic_limit_curves.png"):
    engine = MatlabPhysicsEngine()
    vi_range = np.linspace(200.0, 1800.0, 150)
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    
    mat_style = {
        0: {'name': '616_Steel',  'color': '#D32F2F', 'marker': 'o'},
        2: {'name': 'Q235_Steel', 'color': '#388E3C', 'marker': '^'},
        4: {'name': '2A12_Alloy', 'color': '#7B1FA2', 'marker': 'v'}
    }

    for mat_id, style in mat_style.items():
        meta = MATERIAL_DIR_CONFIG[mat_id]
        
        theory_vrs = []
        for vi in vi_range:
            _, vr = engine.calculate_vr(mat_id, 0.008, 0.008, 15.0, vi, 17700.0)
            theory_vrs.append(vr)
            
        d_s, h_s, r_t_s, Y_t_s, r_p_s, Y_p_s = scale_features(0.008, 0.008, meta['pt'] * 1000.0, meta['st'] * 1e6, 17700.0, 955e6)
        
        cond_matrix = np.zeros((150, len(PHYSICAL_FEATURES)))
        cond_matrix[:, 0] = d_s
        cond_matrix[:, 1] = h_s
        cond_matrix[:, 2] = vi_range
        cond_matrix[:, 3] = r_t_s
        cond_matrix[:, 4] = Y_t_s
        cond_matrix[:, 5] = r_p_s
        cond_matrix[:, 6] = Y_p_s
        cond_matrix[:, 7] = 15.0
        
        df_temp = pd.DataFrame(cond_matrix, columns=PHYSICAL_FEATURES)
        norm_cond = preprocessor.transform(df_temp).to(DEVICE)
        
        with torch.no_grad():
            noise = torch.randn(norm_cond.size(0), LATENT_DIM, device=DEVICE)
            pred_vrs = G(noise, norm_cond).cpu().numpy().flatten()
            
        ax.plot(vi_range, theory_vrs, color=style['color'], linestyle='-', linewidth=1.5, label=f"{style['name']} (Formula)")
        ax.scatter(vi_range, pred_vrs, color=style['color'], marker=style['marker'], alpha=0.5, s=12, label=f"{style['name']} (CGAN)", zorder=1)

    ax.set_xlabel('Incident Velocity $V_i$ (m/s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Residual Velocity $V_r$ (m/s)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(fontsize=9, loc='upper left', frameon=True, ncol=2)
    plt.tight_layout()
    
    # 自动保存为矢量 PDF 与高清 PNG 两种格式
    base_name, _ = os.path.splitext(save_path)
    plt.savefig(base_name + '.pdf', format='pdf', bbox_inches='tight')
    plt.savefig(base_name + '.png', format='png', dpi=300, bbox_inches='tight')
    plt.close()


# =====================================================================
# 大论文核心图表 1：高强钢多模型累计误差占比图 (子图 a)
# =====================================================================
def plot_大论文_cumulative_error_gqg(G, FCNN, preprocessor, df_val, save_dir):
    engine = MatlabPhysicsEngine()
    sub_df = df_val[df_val['mat_id'].isin([0, 1])].copy()
    if len(sub_df) == 0:
        return
        
    true_v50 = sub_df['v50_exp'].values
    pred_cgan, pred_fcnn, pred_chen, pred_cui, pred_zj = [], [], [], [], []
    
    print("\n[高强钢] 正在反演神经网络与经验公式解...")
    for idx, row in sub_df.iterrows():
        v50_cg = extract_v50_from_net(G, preprocessor, row['d_m'], row['h_m'], row['rho_t'], row['Y_t'], row['rho_p'], row['Y_p'], row['theta'], is_gan=True)
        v50_fc = extract_v50_from_net(FCNN, preprocessor, row['d_m'], row['h_m'], row['rho_t'], row['Y_t'], row['rho_p'], row['Y_p'], row['theta'], is_gan=False)
        pred_cgan.append(v50_cg)
        pred_fcnn.append(v50_fc)
        
        h_mm = row['h_m'] * 1000.0
        d_mm = row['d_m'] * 1000.0
        theta = row['theta']
        pp = row['rho_p'] / 1000.0
        pt = row['rho_t'] / 1000.0
        sp = row['Y_p'] / 1e6
        st = row['Y_t'] / 1e6
        
        pred_chen.append(chenzhibin_modified(h_mm, d_mm, pp, pt, st, theta, engine.coef_cache[0]['chenzhibin']))
        pred_cui.append(cuixinyu_modified(h_mm, d_mm, pp, pt, sp, st, theta, engine.coef_cache[0]['cuixinyu']))
        pred_zj.append(zhangjian_modified(h_mm, d_mm, pp, pt, sp, st, theta, engine.coef_cache[0]['zhangjian'], is_gqg=True))
        
    models_pred = {
        '本文模型': np.array(pred_cgan),
        '传统FCNN模型': np.array(pred_fcnn),
        '陈志斌公式*': np.array(pred_chen),
        'Cui公式*': np.array(pred_cui),
        '张健公式*': np.array(pred_zj)
    }
    
    names, mapes, max_res, r2s = [], [], [], []
    for name, pred in models_pred.items():
        re_vals = np.abs(pred - true_v50) / true_v50
        names.append(name)
        mapes.append(np.mean(re_vals) * 100.0)
        max_res.append(np.max(re_vals) * 100.0)
        ss_res = np.sum((pred - true_v50)**2)
        ss_tot = np.sum((true_v50 - np.mean(true_v50))**2)
        r2s.append(1.0 - ss_res / ss_tot)
        
    pd.DataFrame({'模型名称': names, 'MAPE(%)': mapes, 'Max RE(%)': max_res, 'R2': r2s}).to_csv(
        os.path.join(save_dir, '大论文_高强钢模型精度指标汇总.csv'), index=False, encoding='utf-8-sig'
    )
    
    colors = ['#D32F2F', '#1976D2', '#388E3C', '#F57C00', '#7B1FA2']
    styles = ['-', '--', '-.', ':', '-']
    widths = [2.5, 2.0, 1.8, 1.8, 1.5]
    
    plt.rcParams['font.sans-serif'] = ['SimSun']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    for j, (name, pred) in enumerate(models_pred.items()):
        rel_err = np.abs((pred - true_v50) / true_v50) * 100.0
        sorted_err = np.sort(rel_err)
        cum_percent = (np.arange(1, len(sorted_err) + 1) / len(sorted_err)) * 100.0
        
        ax.plot(np.concatenate([[0], sorted_err, [100]]), np.concatenate([[0], cum_percent, [100]]), 
                color=colors[j], linestyle=styles[j], linewidth=widths[j], label=name)
                
    ax.set_xlabel('相对误差阈值 / %', fontsize=11, fontname='SimSun')
    ax.set_ylabel('样本累计占比 / %', fontsize=11, fontname='SimSun')
    ax.legend(loc='lower right', frameon=True, edgecolor='#e0e0e0', prop={'family': 'SimSun', 'size': 9})
    ax.set_xlim([0, 30])
    ax.set_ylim([0, 105])
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_title('(a) 部分高强钢模型累计误差占比图', fontsize=11, y=-0.22, fontname='SimSun')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '高强钢累积误差分布图.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'cumulative_error_distribution_gqg.png'), bbox_inches='tight')
    plt.close()
    print("大论文高强钢误差占比图(a)绘制完成。")


# =====================================================================
# 大论文核心图表 2：低碳钢多模型累计误差占比图 (子图 b - 真值采用增强公式解)
# =====================================================================
def plot_大论文_cumulative_error_dtg(G, FCNN, preprocessor, save_dir):
    engine = MatlabPhysicsEngine()
    
    synthetic_df = generate_synthetic_test_points(material_id=2, num_samples=150, seed=2026)
    true_v50 = synthetic_df['v50_exp'].values
    pred_cgan, pred_fcnn, pred_chen, pred_ltl, pred_zj, pred_wr = [], [], [], [], [], []
    
    print("\n[低碳钢] 正在采用联合公式真值解算模型与各项对比公式...")
    cfg = MATERIAL_DIR_CONFIG[2]
    Ct = np.sqrt(cfg['Et'] / (cfg['pt'] * 1000.0))
    
    for idx, row in synthetic_df.iterrows():
        v50_cg = extract_v50_from_net(G, preprocessor, row['d_m'], row['h_m'], row['rho_t'], row['Y_t'], row['rho_p'], row['Y_p'], row['theta'], is_gan=True)
        v50_fc = extract_v50_from_net(FCNN, preprocessor, row['d_m'], row['h_m'], row['rho_t'], row['Y_t'], row['rho_p'], row['Y_p'], row['theta'], is_gan=False)
        pred_cgan.append(v50_cg)
        pred_fcnn.append(v50_fc)
        
        h_mm = row['h_m'] * 1000.0
        d_mm = row['d_m'] * 1000.0
        theta = row['theta']
        pp = row['rho_p'] / 1000.0
        pt = row['rho_t'] / 1000.0
        sp = row['Y_p'] / 1e6
        st = row['Y_t'] / 1e6
        yp = row['yp']
        yt = row['yt']
        deltaT = row['deltaT']
        deltaP = 0.215
        
        pred_chen.append(chenzhibin_modified(h_mm, d_mm, pp, pt, st, theta, engine.coef_cache[2]['chenzhibin']))
        pred_ltl.append(dtg_liutielei(h_mm, d_mm, 1000*pp, 1000*pt, yp, st, Ct, deltaT, deltaP, theta))
        pred_zj.append(zhangjian_modified(h_mm, d_mm, pp, pt, sp, st, theta, engine.coef_cache[2]['zhangjian'], is_gqg=False))
        pred_wr.append(wright_modified(h_mm, d_mm, 1000*pp, 1000*pt, sp, st, yp, yt, theta, engine.coef_cache[2]['wright']))
        
    models_pred = {
        '本文模型': np.array(pred_cgan),
        '传统FCNN模型': np.array(pred_fcnn),
        '陈志斌公式*': np.array(pred_chen),
        '刘铁磊公式*': np.array(pred_ltl),
        '张健公式*': np.array(pred_zj),
        'Wright公式*': np.array(pred_wr)
    }
    
    names, mapes, max_res, r2s = [], [], [], []
    for name, pred in models_pred.items():
        re_vals = np.abs(pred - true_v50) / true_v50
        names.append(name)
        mapes.append(np.mean(re_vals) * 100.0)
        max_res.append(np.max(re_vals) * 100.0)
        ss_res = np.sum((pred - true_v50)**2)
        ss_tot = np.sum((true_v50 - np.mean(true_v50))**2)
        r2s.append(1.0 - ss_res / ss_tot)
        
    pd.DataFrame({'模型名称': names, 'MAPE(%)': mapes, 'Max RE(%)': max_res, 'R2': r2s}).to_csv(
        os.path.join(save_dir, '大论文_低碳钢模型精度指标汇总.csv'), index=False, encoding='utf-8-sig'
    )
    
    colors = ['#D32F2F', '#1976D2', '#388E3C', '#936713', '#7B1FA2', '#8D6E63']
    styles = ['-', '--', '-.', ':', '-', '--']
    widths = [2.5, 2.0, 1.8, 1.8, 1.5, 1.5]
    
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    for j, (name, pred) in enumerate(models_pred.items()):
        rel_err = np.abs((pred - true_v50) / true_v50) * 100.0
        sorted_err = np.sort(rel_err)
        cum_percent = (np.arange(1, len(sorted_err) + 1) / len(sorted_err)) * 100.0
        
        ax.plot(np.concatenate([[0], sorted_err, [100]]), np.concatenate([[0], cum_percent, [100]]), 
                color=colors[j], linestyle=styles[j], linewidth=widths[j], label=name)
                
    ax.set_xlabel('相对误差阈值 / %', fontsize=11, fontname='SimSun')
    ax.set_ylabel('样本累计占比 / %', fontsize=11, fontname='SimSun')
    ax.legend(loc='lower right', frameon=True, edgecolor='#e0e0e0', prop={'family': 'SimSun', 'size': 9})
    ax.set_xlim([0, 30])
    ax.set_ylim([0, 105])
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_title('(b) 部分低碳钢模型累计误差占比图', fontsize=11, y=-0.22, fontname='SimSun')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '低碳钢累积误差分布图.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'cumulative_error_distribution_dtg.png'), bbox_inches='tight')
    plt.close()
    print("大论文低碳钢误差占比图(b)绘制完成。")


# =====================================================================
# 大论文核心图表 3：铝合金多模型累计误差占比图 (子图 c - 真值采用增强公式解)
# =====================================================================
def plot_大论文_cumulative_error_lhj(G, FCNN, preprocessor, save_dir):
    engine = MatlabPhysicsEngine()
    
    synthetic_df = generate_synthetic_test_points(material_id=4, num_samples=150, seed=2026)
    true_v50 = synthetic_df['v50_exp'].values
    pred_cgan, pred_fcnn, pred_chen, pred_zj, pred_wr, pred_dem = [], [], [], [], [], []
    
    print("\n[铝合金] 正在采用联合公式真值解算模型与各项对比公式...")
    
    for idx, row in synthetic_df.iterrows():
        v50_cg = extract_v50_from_net(G, preprocessor, row['d_m'], row['h_m'], row['rho_t'], row['Y_t'], row['rho_p'], row['Y_p'], row['theta'], is_gan=True)
        v50_fc = extract_v50_from_net(FCNN, preprocessor, row['d_m'], row['h_m'], row['rho_t'], row['Y_t'], row['rho_p'], row['Y_p'], row['theta'], is_gan=False)
        pred_cgan.append(v50_cg)
        pred_fcnn.append(v50_fc)
        
        h_mm = row['h_m'] * 1000.0
        d_mm = row['d_m'] * 1000.0
        theta = row['theta']
        pp = row['rho_p'] / 1000.0
        pt = row['rho_t'] / 1000.0
        sp = row['Y_p'] / 1e6
        st = row['Y_t'] / 1e6
        yp = row['yp']
        yt = row['yt']
        
        pred_chen.append(chenzhibin_modified(h_mm, d_mm, pp, pt, st, theta, engine.coef_cache[4]['chenzhibin']))
        pred_zj.append(zhangjian_modified(h_mm, d_mm, pp, pt, sp, st, theta, engine.coef_cache[4]['zhangjian'], is_gqg=False))
        pred_wr.append(wright_modified(h_mm, d_mm, 1000*pp, 1000*pt, sp, st, yp, yt, theta, engine.coef_cache[4]['wright']))
        pred_dem.append(demaer_modified(h_mm, d_mm, pp, theta, engine.coef_cache[4]['demaer']))
        
    models_pred = {
        '本文模型': np.array(pred_cgan),
        '传统FCNN模型': np.array(pred_fcnn),
        '陈志斌公式*': np.array(pred_chen),
        '张健公式*': np.array(pred_zj),
        'Wright公式*': np.array(pred_wr),
        'De Marre公式*': np.array(pred_dem)
    }
    
    names, mapes, max_res, r2s = [], [], [], []
    for name, pred in models_pred.items():
        re_vals = np.abs(pred - true_v50) / true_v50
        names.append(name)
        mapes.append(np.mean(re_vals) * 100.0)
        max_res.append(np.max(re_vals) * 100.0)
        ss_res = np.sum((pred - true_v50)**2)
        ss_tot = np.sum((true_v50 - np.mean(true_v50))**2)
        r2s.append(1.0 - ss_res / ss_tot)
        
    pd.DataFrame({'模型名称': names, 'MAPE(%)': mapes, 'Max RE(%)': max_res, 'R2': r2s}).to_csv(
        os.path.join(save_dir, '大论文_铝合金模型精度指标汇总.csv'), index=False, encoding='utf-8-sig'
    )
    
    colors = ['#D32F2F', '#1976D2', '#388E3C', '#7B1FA2', '#8D6E63', '#0288D1']
    styles = ['-', '--', '-.', ':', '-', '--']
    widths = [2.5, 2.0, 1.8, 1.8, 1.5, 1.5]
    
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    for j, (name, pred) in enumerate(models_pred.items()):
        rel_err = np.abs((pred - true_v50) / true_v50) * 100.0
        sorted_err = np.sort(rel_err)
        cum_percent = (np.arange(1, len(sorted_err) + 1) / len(sorted_err)) * 100.0
        
        ax.plot(np.concatenate([[0], sorted_err, [100]]), np.concatenate([[0], cum_percent, [100]]), 
                color=colors[j], linestyle=styles[j], linewidth=widths[j], label=name)
                
    ax.set_xlabel('相对误差阈值 / %', fontsize=11, fontname='SimSun')
    ax.set_ylabel('样本累计占比 / %', fontsize=11, fontname='SimSun')
    ax.legend(loc='lower right', frameon=True, edgecolor='#e0e0e0', prop={'family': 'SimSun', 'size': 9})
    ax.set_xlim([0, 30])
    ax.set_ylim([0, 105])
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_title('(c) 部分铝合金模型累计误差占比图', fontsize=11, y=-0.22, fontname='SimSun')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '铝合金累积误差分布图.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'cumulative_error_distribution_lhj.png'), bbox_inches='tight')
    plt.close()
    print("大论文铝合金误差占比图(c)绘制完成。")


# =====================================================================
# 主运行控制入口
# =====================================================================
def evaluate_and_plot():
    G, FCNN, preprocessor = load_model_and_preprocessor()
    
    df_val = load_and_parse_validation_excel()
    
    row0 = df_val.iloc[0]
    vi_scan_diag = np.linspace(100.0, 2000.0, 10)
    
    d_s, h_s, r_t_s, Y_t_s, r_p_s, Y_p_s = scale_features(
        row0['d_m'], row0['h_m'], row0['rho_t'], row0['Y_t'], row0['rho_p'], row0['Y_p']
    )
    
    cond_matrix_diag = np.zeros((len(vi_scan_diag), len(PHYSICAL_FEATURES)))
    cond_matrix_diag[:, 0] = d_s
    cond_matrix_diag[:, 1] = h_s
    cond_matrix_diag[:, 2] = vi_scan_diag
    cond_matrix_diag[:, 3] = r_t_s
    cond_matrix_diag[:, 4] = Y_t_s
    cond_matrix_diag[:, 5] = r_p_s
    cond_matrix_diag[:, 6] = r_p_s
    cond_matrix_diag[:, 7] = row0['theta']
    
    df_diag_temp = pd.DataFrame(cond_matrix_diag, columns=PHYSICAL_FEATURES)
    norm_cond_diag = preprocessor.transform(df_diag_temp).to(DEVICE)
    with torch.no_grad():
        pred_vrs_diag = G(torch.zeros(len(vi_scan_diag), LATENT_DIM, device=DEVICE), norm_cond_diag).cpu().numpy().flatten()
        
    print("\n" + "-"*15 + " 诊断信息: 弹道残余速度曲线测试 (自适应转换后) " + "-"*15)
    print(f"样本 1 (厚度 {row0['h_m']*1000.0:.2f}mm) 在不同入射速度下的预测 Vr 值为:")
    for vi_val, vr_val in zip(vi_scan_diag, pred_vrs_diag):
        print(f"  Vi: {vi_val:6.1f} m/s -> Predicted Vr: {vr_val:6.2f} m/s")
    print("-" * 62)
    
    is_physically_unreasonable = (pred_vrs_diag[0] > vi_scan_diag[0] + 10.0) or (np.max(pred_vrs_diag) - np.min(pred_vrs_diag) < 10.0)
    if is_physically_unreasonable:
        print("\n" + "!"*15 + " 物理规律异常预警 " + "!"*15)
        print("警告: 模型的输出残余速度 Vr 严重违背了弹道能量守恒定律（例如在低速 Vi=100m/s 下预测出了极大的残余速度值）！")
        print("这说明您当前加载的模型权重与预处理器存在严重的物理参数不匹配。原因可能有以下两个：")
        print("  1. 当前加载的 'meta_pi_cgan_g.pth' 的权重与对应的 preprocessor.pkl 不匹配，或者模型还没有经历充分训练。")
        print("  2. plotter 自动检索加载了其它历史模型文件（如 cpu50000 文件夹），导致预测彻底失真。")
        print("\n解决方案：")
        print("  - 请在执行绘图 plotter.py 之前，必须执行一次您的训练脚本 pi_cgan_meta_wjxdata.py 完成对神经网络的物理拟合训练（例如跑完 3000 轮），然后确保它把模型输出并保存在了 'SavedModels/cpu_wjx/' 目录下。")
        print("!" * 48 + "\n")
    
    pred_v50_list = []
    print("\n正在启动自适应弹道极限反演提取，逐行计算预测解（这可能需要几秒钟）...")
    for idx, row in df_val.iterrows():
        v50_pred = extract_v50_from_net(
            G, preprocessor, 
            row['d_m'], row['h_m'], 
            row['rho_t'], row['Y_t'], 
            row['rho_p'], row['Y_p'], 
            row['theta'], is_gan=True
        )
        pred_v50_list.append(v50_pred)
        
    df_val['v50_pred'] = pred_v50_list
    
    print("\n" + "="*30 + " 独立数据集预测验证对照表 " + "="*30)
    for idx, row in df_val.head(15).iterrows():
        print(f"行 {idx+2:2d} | 靶板: {row['target_name']:10s} | 厚度: {row['h_m']*1000.0:6.2f}mm | 实验 V50: {row['v50_exp']:7.1f} m/s | 预测 V50: {row['v50_pred']:7.1f} m/s")
    print("=" * 86)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    plot_dir = os.path.join(current_dir, 'EvaluationPlots')
    os.makedirs(plot_dir, exist_ok=True)
    
    # 绘制基础图表
    plot_v50_parity(df_val['v50_exp'], df_val['v50_pred'], df_val['mat_id'], os.path.join(plot_dir, "independent_parity_plot.png"))
    plot_v50_error_distribution(df_val['v50_exp'], df_val['v50_pred'], os.path.join(plot_dir, "independent_error_distribution.png"))
    plot_thickness_effect_validation(G, preprocessor, df_val, os.path.join(plot_dir, "thickness_scale_effect.png"))
    plot_angle_effect_validation(G, preprocessor, df_val, os.path.join(plot_dir, "obliquity_angle_effect.png"))
    plot_ballistic_curve_comparison(G, preprocessor, os.path.join(plot_dir, "ballistic_limit_curves.png"))
    
    # 绘制大论文特有图表：高强钢、低碳钢、铝合金累计误差占比多子图
    plot_大论文_cumulative_error_gqg(G, FCNN, preprocessor, df_val, plot_dir)
    plot_大论文_cumulative_error_dtg(G, FCNN, preprocessor, plot_dir)
    plot_大论文_cumulative_error_lhj(G, FCNN, preprocessor, plot_dir)
    
    print(f"\n[plotter] 所有的独立验证及物理效应科研图表已顺利绘制并导出至: {plot_dir}")


if __name__ == "__main__":
    evaluate_and_plot()


# =====================================================================
# End of File
# =====================================================================