# physics_model.py
import os
import numpy as np
from scipy.io import loadmat

# 5种材料的基础属性与对应的系数文件夹名称
MATERIAL_DIR_CONFIG = {
    0: {
        'name': '616_Steel',
        'pp': 17.7, 'pt': 7.78, 'sp': 980.0, 'st': 1540.4,
        'dir': '001高强钢公式拟合-616',
        'mat_files': {
            'demaer': 'variables_gqg_demaer.mat',
            'cuixinyu': 'variables_gqg_cuixinyu.mat',
            'zhangjian': 'variables_gqg_zhangjian.mat',
            'chenzhibin': 'variables_gqg_chenzhibin.mat',
            'huangchangqiang': 'variabes_gqg_huangchangqiang.mat'
        }
    },
    1: {
        'name': 'GY5_Steel',
        'pp': 17.7, 'pt': 7.85, 'sp': 980.0, 'st': 1650.0,
        'dir': '002高强钢公式拟合-GY5',
        'mat_files': {
            'demaer': 'variables_gqg_demaer.mat',
            'cuixinyu': 'variables_gqg_cuixinyu.mat',
            'zhangjian': 'variables_gqg_zhangjian.mat',
            'chenzhibin': 'variables_gqg_chenzhibin.mat',
            'huangchangqiang': 'variabes_gqg_huangchangqiang.mat'
        }
    },
    2: {
        'name': 'Q235_Steel',
        'pp': 17.7, 'pt': 7.78, 'sp': 980.0, 'st': 451.7, 'yp': 731.0, 'yt': 274.0,
        'deltaT': 0.337, 'deltaP': 0.215, 'Et': 203000000000.0,
        'dir': '003低碳钢公式拟合-Q235A',
        'mat_files': {
            'demaer': 'variables_dtg_demaer.mat',
            'zhangjian': 'variables_dtg_zhangjian.mat',
            'chenzhibin': 'variables_dtg_chenzhibin.mat',
            'huangchangqiang': 'variabes_dtg_huangchangqiang.mat',
            'wright': 'variables_dtg_wright.mat'
        }
    },
    3: {
        'name': 'Q345E_Steel',
        'pp': 17.7, 'pt': 7.78, 'sp': 980.0, 'st': 518.0, 'yp': 731.0, 'yt': 413.0,
        'deltaT': 0.223, 'deltaP': 0.215, 'Et': 203000000000.0,
        'dir': '004低碳钢公式拟合-Q345E',
        'mat_files': {
            'demaer': 'variables_dtg_demaer.mat',
            'zhangjian': 'variables_dtg_zhangjian.mat',
            'chenzhibin': 'variables_dtg_chenzhibin.mat',
            'huangchangqiang': 'variabes_dtg_huangchangqiang.mat',
            'wright': 'variables_dtg_wright.mat'
        }
    },
    4: {
        'name': '2A12_Alloy',
        'pp': 17.7, 'pt': 2.785, 'sp': 980.0, 'st': 465.0, 'yp': 731.0, 'yt': 274.0,
        'deltaT': 0.2075, 'deltaP': 0.215,
        'dir': '005铝合金公式拟合-2A12',
        'mat_files': {
            'demaer': 'variables_lhj_demaer.mat',
            'zhangjian': 'variables_lhj_zhangjian.mat',
            'chenzhibin': 'variables_lhj_chenzhibin.mat',
            'huangchangqiang': 'variabes_lhj_huangchangqiang.mat',
            'wright': 'variables_lhj_wright.mat'
        }
    }
}


# =====================================================================
# 全自适应变量值提取器（彻底解决隐藏字符、大小写、命名不规范问题）
# =====================================================================
def get_mat_val(mat_dict, name, default=None):
    """
    自适应提取器：不限大小写、自动清除空格，并在未找到时友好提示实际包含的变量名。
    """
    search_name = name.lower().strip()
    
    # 1. 精确匹配
    if name in mat_dict:
        val = mat_dict[name]
        return float(val.item()) if hasattr(val, 'item') else float(val)
        
    # 2. 模糊匹配（忽略大小写与首尾空格）
    for k, v in mat_dict.items():
        if k.lower().strip() == search_name:
            return float(v.item()) if hasattr(v, 'item') else float(v)
            
    # 3. 兜底默认值
    if default is not None:
        return default
        
    # 4. 报错提示，清晰显示实际键值
    available_keys = [k for k in mat_dict.keys() if not k.startswith('__')]
    raise KeyError(f"无法在 MAT 文件中找到变量 '{name}'。该文件当前包含的变量有: {available_keys}")


def get_r2_from_mat(mat_dict, default_val=0.95):
    """
    自适应获取 R2：自动兼容各种命名变体
    """
    for key in ['R2_dtg', 'R2_gqg', 'R2_lhj', 'R2']:
        val = get_mat_val(mat_dict, key, default=-1.0)
        if val != -1.0:
            return val
            
    # 模糊匹配包含 r2 字符的任何变量
    for key, v in mat_dict.items():
        if 'r2' in key.lower():
            return float(v.item()) if hasattr(v, 'item') else float(v)
            
    return default_val


# =====================================================================
# 子公式部分（已全部升级为自适应提取模式）
# =====================================================================
def demaer_modified(h, d, pp, theta, coef):
    h_dm, d_dm = h / 100.0, d / 100.0
    mp = np.pi * (d_dm / 10.0)**3 * pp * 1000.0 / 6.0
    cos_val = np.cos(np.radians(theta))
    a1 = get_mat_val(coef, 'a1')
    return float(a1 * d_dm**0.75 * h_dm**0.7 / (mp**0.5 * cos_val))

def cuixinyu_modified(h, d, pp, pt, sp, st, theta, coef):
    h_dm, d_dm = h / 100.0, d / 100.0
    mp = np.pi * (d_dm / 10.0)**3 * pp * 1000.0 / 6.0
    cos_val = np.cos(np.radians(theta))
    a1 = get_mat_val(coef, 'a1')
    a2 = get_mat_val(coef, 'a2')
    a3 = get_mat_val(coef, 'a3')
    term1 = (pp / pt)**a2
    term2 = (sp / st)**a3
    return float(a1 * term1 * term2 * d_dm**0.75 * h_dm**0.7 / (mp**0.5 * cos_val))

def zhangjian_modified(h, d, pp, pt, sp, st, theta, coef, is_gqg=True):
    cos_val = np.cos(np.radians(theta))
    sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
    threshold = 1.0 if is_gqg else get_mat_val(coef, 'alpha_1')
    
    if h / d < threshold:
        a1_1 = get_mat_val(coef, 'a1_1')
        a2_1 = get_mat_val(coef, 'a2_1')
        a3_1 = get_mat_val(coef, 'a3_1')
        a4_1 = get_mat_val(coef, 'a4_1')
        a5_1 = get_mat_val(coef, 'a5_1')
        return float(a1_1 * (h/d)**a2_1 * (pt/pp)**a3_1 * (st/sp)**a4_1 * sec_theta**a5_1)
    else:
        a1_2 = get_mat_val(coef, 'a1_2')
        a2_2 = get_mat_val(coef, 'a2_2')
        a3_2 = get_mat_val(coef, 'a3_2')
        a4_2 = get_mat_val(coef, 'a4_2')
        a5_2 = get_mat_val(coef, 'a5_2')
        return float(a1_2 * (h/d)**a2_2 * (pt/pp)**a3_2 * (st/sp)**a4_2 * sec_theta**a5_2)

def chenzhibin_modified(h, d, pp, pt, st, theta, coef):
    cos_val = np.cos(np.radians(theta))
    a1 = get_mat_val(coef, 'a1')
    a2 = get_mat_val(coef, 'a2')
    a3 = get_mat_val(coef, 'a3')
    a4 = get_mat_val(coef, 'a4')
    a5 = get_mat_val(coef, 'a5')
    a6 = get_mat_val(coef, 'a6')
    a7 = get_mat_val(coef, 'a7')
    return float(a1 * h**a2 * st**a3 * pt**a4 * d**a5 * pp**a6 * cos_val**a7)

def huangchangqiang_modified(h, d, pp, pt, st, theta, coef):
    cos_val = np.cos(np.radians(theta))
    sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
    a1 = get_mat_val(coef, 'a1')
    a2 = get_mat_val(coef, 'a2')
    a3 = get_mat_val(coef, 'a3')
    return float(a1 * (h/d)**a2 * pt**0.3 * pp**-0.8 * st**0.5 * sec_theta**a3)

def wright_modified(h, d, pp, pt, sp, st, yp, yt, theta, coef):
    cos_val = np.cos(np.radians(theta))
    sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
    k1 = get_mat_val(coef, 'k1')
    k2 = get_mat_val(coef, 'k2')
    k3 = get_mat_val(coef, 'k3')
    k4 = get_mat_val(coef, 'k4')
    v50_sq = 0.5 * (sp + yp) * 1000000.0 * k1 * (h * sec_theta / d)**k2 * ((sp + yp)/(st + yt))**k3 * (pp/pt)**k4 / pp
    return float(np.sqrt(np.maximum(v50_sq, 0.0)))

def dtg_liutielei(h, d, pp, pt, yp, st, Ct, deltaT, deltaP, theta):
    cos_val = np.cos(np.radians(theta))
    sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0
    mass_ratio = pp / pt
    v50 = 125.0 * (h / d)**0.85 * mass_ratio**0.35 * (st / yp)**0.4 * (1.0 + deltaT)**0.5 * sec_theta
    return float(v50)


# =====================================================================
# 滤波器
# =====================================================================
def weighted_fixed_threshold_filter(predictions, weights, percent_threshold):
    num_models = len(predictions)
    weighted_mean = np.sum(predictions * weights) / np.sum(weights)
    median_val = np.median(predictions)
    
    if median_val == 0:
        rel_dev = np.zeros_like(predictions)
    else:
        rel_dev = np.abs(predictions - median_val) / median_val * 100.0
        
    valid_mask = (rel_dev <= percent_threshold) | (weights > 1.02 / num_models)
    valid_preds = predictions[valid_mask]
    valid_weights = weights[valid_mask]
    
    if len(valid_preds) > 0:
        return np.sum(valid_preds * valid_weights) / np.sum(valid_weights)
    else:
        return weighted_mean


# =====================================================================
# 物理公式引擎类
# =====================================================================
class MatlabPhysicsEngine:
    def __init__(self, formula_root=None):
        if formula_root is None:
            self.formula_root = os.path.dirname(os.path.abspath(__file__))
        else:
            self.formula_root = formula_root
            
        self.coef_cache = {}
        self._load_all_mat_coefficients()

    def _find_file_recursively(self, base_dir, target_filename):
        for root, dirs, files in os.walk(base_dir):
            if target_filename in files:
                return os.path.join(root, target_filename)
        return None

    def _load_all_mat_coefficients(self):
        for mat_id, config in MATERIAL_DIR_CONFIG.items():
            self.coef_cache[mat_id] = {}
            mat_dir = os.path.join(self.formula_root, config['dir'])
            
            if not os.path.exists(mat_dir):
                print(f"[Warning] 无法找到材料 {config['name']} 的系数文件夹 {mat_dir}，请确认路径位置")
                continue

            for model_name, file_name in config['mat_files'].items():
                found_path = self._find_file_recursively(mat_dir, file_name)
                if found_path:
                    try:
                        self.coef_cache[mat_id][model_name] = loadmat(found_path)
                    except Exception as e:
                        print(f"[Error] 读取 mat 文件出错 {found_path}: {e}")
                else:
                    print(f"[Warning] 在 {mat_dir} 及其子文件夹中未找到 mat 文件: {file_name}")

    def calculate_ensemble_v50(self, material_id, h, d, theta):
        cfg = MATERIAL_DIR_CONFIG.get(material_id)
        cache = self.coef_cache.get(material_id)
        if not cfg or not cache or not cache.keys():
            return 0.0

        if material_id in [0, 1]:  # 高强钢
            pred_chen = chenzhibin_modified(h, d, cfg['pp'], cfg['pt'], cfg['st'], theta, cache['chenzhibin'])
            pred_dem = demaer_modified(h, d, cfg['pp'], theta, cache['demaer'])
            pred_cui = cuixinyu_modified(h, d, cfg['pp'], cfg['pt'], cfg['sp'], cfg['st'], theta, cache['cuixinyu'])
            pred_hcq = huangchangqiang_modified(h, d, 1000*cfg['pp'], 1000*cfg['pt'], 1000000*cfg['st'], theta, cache['huangchangqiang'])
            pred_zj = zhangjian_modified(h, d, cfg['pp'], cfg['pt'], cfg['sp'], cfg['st'], theta, cache['zhangjian'], is_gqg=True)

            predictions = np.array([pred_chen, pred_dem, pred_hcq, pred_zj, pred_cui])
            
            r2 = np.array([
                get_r2_from_mat(cache['chenzhibin']),
                get_r2_from_mat(cache['demaer']),
                get_r2_from_mat(cache['huangchangqiang']),
                get_r2_from_mat(cache['zhangjian']),
                get_r2_from_mat(cache['cuixinyu'])
            ])
            weights = (r2 ** 2) / np.sum(r2 ** 2)
            return weighted_fixed_threshold_filter(predictions, weights, 45)

        elif material_id in [2, 3]:  # 低碳钢
            Ct = np.sqrt(cfg['Et'] / (cfg['pt'] * 1000.0))
            
            pred_chen = chenzhibin_modified(h, d, cfg['pp'], cfg['pt'], cfg['st'], theta, cache['chenzhibin'])
            pred_dem = demaer_modified(h, d, cfg['pp'], theta, cache['demaer'])
            pred_wr = wright_modified(h, d, 1000*cfg['pp'], 1000*cfg['pt'], cfg['sp'], cfg['st'], cfg['yp'], cfg['yt'], theta, cache['wright'])
            pred_hcq = huangchangqiang_modified(h, d, 1000*cfg['pp'], 1000*cfg['pt'], 1000000*cfg['st'], theta, cache['huangchangqiang'])
            pred_zj = zhangjian_modified(h, d, cfg['pp'], cfg['pt'], cfg['sp'], cfg['st'], theta, cache['zhangjian'], is_gqg=False)
            pred_ltl = dtg_liutielei(h, d, 1000*cfg['pp'], 1000*cfg['pt'], cfg['yp'], cfg['st'], Ct, cfg['deltaT'], cfg['deltaP'], theta)

            predictions = np.array([pred_dem, pred_hcq, pred_chen, pred_zj, pred_wr, pred_ltl])
            
            r2 = np.array([
                get_r2_from_mat(cache['demaer']),
                get_r2_from_mat(cache['huangchangqiang']),
                get_r2_from_mat(cache['chenzhibin']),
                get_r2_from_mat(cache['zhangjian']),
                get_r2_from_mat(cache['wright']),
                0.9525
            ])
            weights = (r2 ** 2) / np.sum(r2 ** 2)
            return weighted_fixed_threshold_filter(predictions, weights, 15)

        elif material_id == 4:  # 铝合金
            pred_chen = chenzhibin_modified(h, d, cfg['pp'], cfg['pt'], cfg['st'], theta, cache['chenzhibin'])
            pred_dem = demaer_modified(h, d, cfg['pp'], theta, cache['demaer'])
            pred_wr = wright_modified(h, d, 1000*cfg['pp'], 1000*cfg['pt'], cfg['sp'], cfg['st'], cfg['yp'], cfg['yt'], theta, cache['wright'])
            pred_hcq = huangchangqiang_modified(h, d, 1000*cfg['pp'], 1000*cfg['pt'], 1000000*cfg['st'], theta, cache['huangchangqiang'])
            pred_zj = zhangjian_modified(h, d, cfg['pp'], cfg['pt'], cfg['sp'], cfg['st'], theta, cache['zhangjian'], is_gqg=False)

            predictions = np.array([pred_dem, pred_hcq, pred_chen, pred_zj, pred_wr])
            
            r2 = np.array([
                get_r2_from_mat(cache['demaer']),
                get_r2_from_mat(cache['huangchangqiang']),
                get_r2_from_mat(cache['chenzhibin']),
                get_r2_from_mat(cache['zhangjian']),
                get_r2_from_mat(cache['wright'])
            ])
            weights = (r2 ** 2) / np.sum(r2 ** 2)
            return weighted_fixed_threshold_filter(predictions, weights, 15)

        return 0.0

    def calculate_vr(self, material_id, d_m, h_m, theta_deg, Vi, rho_p=17700.0):
        cfg = MATERIAL_DIR_CONFIG.get(material_id)
        if not cfg:
            return 0.0, 0.0

        d_mm = d_m * 1000.0
        h_mm = h_m * 1000.0

        v50 = self.calculate_ensemble_v50(material_id, h_mm, d_mm, theta_deg)

        theta_rad = np.radians(theta_deg)
        cos_val = np.cos(theta_rad)
        sec_theta = 1.0 / cos_val if np.abs(cos_val) > 1e-4 else 1000.0

        m_p = (np.pi * d_m**3 / 6.0) * rho_p
        m_plug = (np.pi * d_m**2 / 4.0) * (h_m * sec_theta) * (cfg['pt'] * 1000.0)
        mass_ratio = m_p / (m_p + m_plug)

        if Vi > v50:
            Vr = mass_ratio * np.sqrt(np.maximum(Vi**2 - v50**2, 0.0))
        else:
            Vr = 0.0

        return v50, Vr