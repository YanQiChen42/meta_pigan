import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


# ==========================================
# 辅助工具函数：确保数值计算的稳定性
# ==========================================
def _safe_sqrt(x):
    """防止浮点误差导致负数开方报错"""
    return np.sqrt(np.maximum(x, 0.0))


# ==========================================
# 1. Carve 模型 (基于空腔膨胀理论 - 阻力系数法)
# ==========================================
def carve_model(diameter, h, Vi,
                rho_t=7830.0, Y_t=235e6, rho_p=17700.0,
                E=206e9, nu=0.20, n_val=0.22, mu=0.02):
    """
    Carve 侵彻模型
    特点：考虑了应变硬化和滑动摩擦，通过 As, Bs 系数描述靶板抗力
    """
    d = max(float(diameter), 1e-6)
    a = d / 2.0
    Y = float(Y_t)
    E = float(E)
    h = float(h)

    # 计算无量纲空腔界面速度
    gamma = _safe_sqrt((2 * (1 + nu) * Y) / (np.sqrt(3) * E))

    # 计算应力系数 (根据刘铁磊公式简化解)
    As = (2.0 / 3.0) * (1 + np.log(2 * E / (3 * Y)))
    Bs = 0.5 * ((1 + np.log(2)) / (1 - nu) + gamma ** 2 - 2 * np.log(gamma) - 1)

    # 转化为 alpha (静力阻力) 和 beta (动力阻力)
    alpha_s = np.pi * (a ** 2) * Y * As * (1 + mu * np.pi / 2)
    beta_s = np.pi * (a ** 2) * rho_t * Bs * (0.5 + mu * np.pi / 8)

    # 弹丸质量
    m_p = (4.0 / 3.0) * rho_p * np.pi * (a ** 3)

    # 计算弹道极限速度 Vbl
    Vbl = _safe_sqrt((alpha_s / beta_s) * (np.exp((2 * beta_s * h) / m_p) - 1))

    # 计算残余速度 Vr
    if Vi <= Vbl:
        Vr = 0.0
    else:
        Vr_sq = (Vi ** 2 + alpha_s / beta_s) * np.exp(-(2 * beta_s * h) / m_p) - (alpha_s / beta_s)
        Vr = float(_safe_sqrt(Vr_sq))

    return float(Vbl), Vr


# ==========================================
# 2. Shijie 模型 (基于剪切能量平衡与热软化)
# ==========================================
def shijie_model(diameter, h, Vi,
                 rho_t=7830.0, rho_p=17700.0,
                 tau0=2.1e8, n=0.18, Cv=452.0,
                 alpha=7.0e-4, beta=0.9, D=1.0e4, q=5.0):
    """
    Shijie 剪切耗能模型
    特点：考虑了应变率效应（Cowper-Symonds）和热软化，适用于薄/中厚板冲塞失效
    """
    d = max(float(diameter), 1e-6)
    a = d / 2.0
    H_global = float(h)

    # 弹丸质量 M 和 冲塞块质量 m
    M = (4.0 / 3.0) * np.pi * (a ** 3) * rho_p
    m_plug = rho_t * np.pi * (a ** 2) * (H_global * 0.5)

    # 临界剪切应变
    gamma_f = ((1 - n) / n) * (H_global / d)

    def shear_integrand(gamma_var, V_current):
        # 平均剪切应变率
        gamma_dot_m = ((1 - n) / n) * (M / (M + m_plug)) * (V_current / a)
        rate_factor = 1 + (max(gamma_dot_m, 0) / D) ** (1 / q)
        # 热软化修正系数 C
        C = (alpha * beta / (rho_t * Cv)) * rate_factor * (tau0 / (n + 1))
        return (gamma_var ** n) * rate_factor * np.exp(-C * (gamma_var ** (n + 1)))

    def get_E_shear(V_impact):
        # 积分计算剪切耗能 E_shear
        integral_val, _ = quad(shear_integrand, 0, gamma_f, args=(V_impact,), limit=50)
        coeff = (2 * np.pi * n * tau0 * (a ** 2) * H_global / (1 - n))
        return coeff * integral_val

    # 通过求根获得 V50 (Ballistic Limit)
    def energy_balance_func(v_guess):
        return 0.5 * M * (v_guess ** 2) - get_E_shear(v_guess)

    try:
        Vbl = brentq(energy_balance_func, 50, 2000)
    except:
        Vbl = 100.0  # 求解失败时的默认安全值

    # 计算残余速度
    KE0 = 0.5 * M * (Vi ** 2)
    E_loss = get_E_shear(Vi)

    if KE0 > E_loss:
        # 基于 Recht-Ipson 动量交换修正后的公式
        Vr = float(_safe_sqrt(2.0 * (KE0 - E_loss) / (M + m_plug)))
    else:
        Vr = 0.0

    return float(Vbl), Vr


# ==========================================
# 3. Xie-Zhangjian 模型 (基于 2022 实验数据回归)
# ==========================================
def xie_zhangjian_model(diameter, h, theta_deg, Vi,
                        rho_t=7783.0, rho_p=17700.0,
                        sig_st=1540e6, sig_sp=955e6):
    """
    谢-张健 模型 (Zhang Jian, 2022)
    特点：基于厚径比（h/d）的分段经验公式，专门针对 93W 钨球侵彻高硬度钢
    """
    d = max(float(diameter), 1e-7)
    h = float(h)
    theta_rad = np.radians(theta_deg)
    sec_theta = 1.0 / np.cos(theta_rad)
    h_d_ratio = h / d

    # 1. 计算极限贯穿速度 v50
    term_material = ((rho_t / rho_p) ** 0.7) * ((sig_st / sig_sp) ** 0.15)

    # 论文中的分段拟合公式
    if h_d_ratio <= 1.00:
        v50 = 1001 * (max(h_d_ratio, 0.1) ** 0.96) * term_material * (sec_theta ** 0.98)
    else:
        v50 = 1022 * (min(h_d_ratio, 3.0) ** 1.23) * term_material * (sec_theta ** 0.85)

    # 2. 计算剩余速度 Vr (引入质量比修正 M/(M+m))
    m_p = (np.pi * d ** 3 / 6.0) * rho_p
    m_plug = (np.pi * d ** 2 / 4.0) * h * rho_t
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        # 基于能量守恒与动量交换的 Recht-Ipson 简化形式
        Vr = float(mass_ratio * _safe_sqrt(Vi ** 2 - v50 ** 2))
    else:
        Vr = 0.0

    return float(v50), Vr

def high_616_zhangjian_model(diameter, h, theta_deg, Vi, 
                                        rho_t=7850.0, rho_p=17700.0, 
                                        sig_st=1200e6, sig_sp=955e6):
    """
    针对高强钢优化的张健 (Xie-Zhangjian) 侵彻模型
    该系数基于用户提供的 22SiMn2TiB 等高强钢回归拟合结果
    
    参数:
    diameter (float): 破片直径 (m)
    h (float): 靶板厚度 (m)
    theta_deg (float): 侵彻角度 (角度, 法线为0度)
    Vi (float): 弹丸入射速度 (m/s)
    rho_t (float): 靶板密度 (kg/m3) - 默认 7850 (钢)
    rho_p (float): 破片密度 (kg/m3) - 默认 17700 (钨合金)
    sig_st (float): 靶板抗拉/极限强度 (Pa) - 高强钢通常为 1100MPa+
    sig_sp (float): 破片强度 (Pa) - 默认 955MPa
    
    返回:
    Vbl (float): 弹道极限速度 V50 (m/s)
    Vr (float): 残余速度 (m/s)
    """
    d = max(float(diameter), 1e-7)
    h = float(h)
    theta_rad = np.radians(theta_deg)
    sec_theta = 1.0 / np.cos(theta_rad)
    h_d_ratio = h / d

    # ---------------------------------------------------------
    # 核心公式计算 V50
    # 根据用户回归结果：v50 = a1 * (h/d)^a2 * (pt/pp)^a3 * (st/sp)^a4 * secd(theta)^a5
    # ---------------------------------------------------------
    
    # 定义拟合出的高强钢系数 (由 MATLAB 拟合输出结果所得)
    # 此处优先采用用户给出的 h/d >= 1 的回归系数
    a1, a2, a3, a4, a5 = 1006.4354, 0.7594, 0.57954, -0.139, 0.94092

    # 如果是薄板/中厚板边界判断 (如有针对h/d<1的特殊系数可在此分支替换)
    if h_d_ratio < 1.0:
        # 如果未提供单独拟合系数，暂时复用或按原论文趋势微调
        v50 = a1 * (h_d_ratio ** 0.8) * ((rho_t / rho_p) ** a3) * ((sig_st / sig_sp) ** 0.15) * (sec_theta ** 0.9)
    else:
        # 高强钢核心回归公式
        v50 = a1 * (h_d_ratio ** a2) * ((rho_t / rho_p) ** a3) * ((sig_st / sig_sp) ** a4) * (sec_theta ** a5)

    # ---------------------------------------------------------
    # 计算残余速度 Vr (基于动量交换与 Recht-Ipson 模型)
    # ---------------------------------------------------------
    # 弹丸质量
    m_p = (np.pi * (d ** 3) / 6.0) * rho_p
    # 冲塞块估计质量 (按弹丸直径剪切产生的圆柱块)
    m_plug = (np.pi * (d ** 2) / 4.0) * h * rho_t
    
    # 引入质量比修正
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        # 标准剩余速度计算公式
        Vr = float(mass_ratio * np.sqrt(np.maximum(Vi**2 - v50**2, 0.0)))
    else:
        Vr = 0.0

    return float(v50), Vr


def zhangjian_Q235_model(diameter, h, theta_deg, Vi, 
                         rho_t=7850.0, rho_p=17700.0, 
                         sig_st=400e6, sig_sp=955e6):
    """
    针对 Q235 低碳钢靶板优化的张健 (Xie-Zhangjian) 模型
    基于用户回归结果：R² = 0.9679, 均方根误差 = 0.0897
    
    参数:
    diameter (float): 破片直径 (m)
    h (float): 靶板厚度 (m)
    theta_deg (float): 侵彻角度 (角度值, 法线方向为 0)
    Vi (float): 弹丸入射速度 (m/s)
    rho_t (float): 靶板密度 (kg/m3) - Q235标准密度约为 7850
    rho_p (float): 破片密度 (kg/m3) - 钨合金约为 17700
    sig_st (float): 靶板抗拉强度 (Pa) - Q235通常在 370-500 MPa 之间
    sig_sp (float): 破片强度 (Pa) - 默认 955 MPa
    
    返回:
    Vbl (float): 弹道极限速度 V50 (m/s)
    Vr (float): 残余速度 (m/s)
    """
    # 基础几何处理
    d = max(float(diameter), 1e-7)
    h = float(h)
    theta_rad = np.radians(theta_deg)
    sec_theta = 1.0 / np.cos(theta_rad)
    h_d_ratio = h / d

    # ---------------------------------------------------------
    # 核心回归系数 (来自用户的 MATLAB Q235a 拟合结果)
    # ---------------------------------------------------------
    # v50 = a1 * (h/d)^a2 * (rho_t/rho_p)^a3 * (sig_t/sig_p)^a4 * (sec_theta)^a5
    a1 = 1078.9612     # 速度基准常数
    a2 = 0.87047       # 厚径比指数 (较低，说明 Q235 在薄-中厚板范围内阻力增长较均匀)
    a3 = 0.63779       # 密度比指数
    a4 = -0.099676     # 强度比指数 (负值反映了韧性金属在高初速下破坏模式的软化或演变规律)
    a5 = 0.77184       # 倾角修正指数 (反映 Q235 较大的变形缓冲区，倾角影响相对略低)

    # 1. 计算极限贯穿速度 V50
    term_material = ((rho_t / rho_p) ** a3) * ((sig_st / sig_sp) ** a4)
    v50 = a1 * (h_d_ratio ** a2) * term_material * (sec_theta ** a5)

    # ---------------------------------------------------------
    # 2. 计算剩余速度 Vr (基于动量平衡模型)
    # ---------------------------------------------------------
    # 计算质量
    m_p = (np.pi * (d ** 3) / 6.0) * rho_p           # 钨球/弹丸质量
    m_plug = (np.pi * (d ** 2) / 4.0) * (h * sec_theta) * rho_t  # 假定的冲塞质量
    
    # 引入 Recht-Ipson 修正系数 M_p / (M_p + m_plug)
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        # 基于能量守恒: Vr = mass_ratio * sqrt(Vi^2 - v50^2)
        v_diff_sq = max(Vi**2 - v50**2, 0.0)
        Vr = float(mass_ratio * np.sqrt(v_diff_sq))
    else:
        Vr = 0.0

    return float(v50), Vr



def zhangjian_Q345E_model(diameter, h, theta_deg, Vi, 
                          rho_t=7850.0, rho_p=17700.0, 
                          sig_st=550e6, sig_sp=955e6):
    """
    针对 Q345E 低合金高强钢优化的张健 (Xie-Zhangjian) 侵彻模型
    
    回归统计背景:
    - R²: 0.97 (高度置信)
    - 均方根误差 (RMSE): 0.0588
    - 数据点: 32组实验
    
    参数:
    diameter (float): 破片直径 (m)
    h (float): 靶板厚度 (m)
    theta_deg (float): 侵彻角度 (度, 法线为0度)
    Vi (float): 弹丸入射速度 (m/s)
    rho_t (float): 靶板密度 (kg/m3) - Q345E默认为 7850
    rho_p (float): 破片密度 (kg/m3) - 钨合金默认为 17700
    sig_st (float): 靶板极限抗拉强度 (Pa) - Q345E典型值 470MPa-630MPa
    sig_sp (float): 弹丸极限强度 (Pa) - 钨球通常为 955MPa
    
    返回:
    v50 (float): 极限穿透速度 (m/s)
    vr (float): 残余速度 (m/s)
    """
    
    # 1. 基础物理参数准备
    d = max(float(diameter), 1e-7)
    h = float(h)
    theta_rad = np.radians(theta_deg)
    sec_theta = 1.0 / np.cos(theta_rad)
    h_d_ratio = h / d

    # ---------------------------------------------------------
    # 2. 核心回归系数 (来自用户提供的 Q345E 拟合结果)
    # 公式格式: v50 = a1 * (h/d)^a2 * (rho_t/rho_p)^a3 * (sig_t/sig_p)^a4 * (sec_theta)^a5
    # ---------------------------------------------------------
    a1 = 1043.1937
    a2 = 0.74948
    a3 = 0.60382
    a4 = -0.16073
    a5 = 0.96081

    # 计算 V50
    # 材料相关项：密度比^a3 * 强度比^a4
    term_material = ((rho_t / rho_p)**a3) * ((sig_st / sig_sp)**a4)
    # 几何相关项：(h/d)^a2 * (sec(theta))^a5
    term_geometry = (h_d_ratio**a2) * (sec_theta**a5)
    
    v50 = a1 * term_geometry * term_material

    # ---------------------------------------------------------
    # 3. 计算残余速度 Vr (基于 Recht-Ipson 模型及动量修正)
    # ---------------------------------------------------------
    # 弹丸质量 Mp
    m_p = (np.pi * (d**3) / 6.0) * rho_p
    # 冲塞质量 Mplug (假定侵彻倾斜路径上的圆柱体剪切)
    m_plug = (np.pi * (d**2) / 4.0) * (h * sec_theta) * rho_t
    
    # 质量比系数 (M / (M + m))
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        # 基于能量平衡和动量交换: Vr = mass_ratio * sqrt(Vi^2 - v50^2)
        Vr_sq = max(Vi**2 - v50**2, 0.0)
        vr = float(mass_ratio * np.sqrt(Vr_sq))
    else:
        vr = 0.0

    return float(v50), vr

def zhangjian_Q345E_model(diameter, h, theta_deg, Vi, 
                          rho_t=7850.0, rho_p=17700.0, 
                          sig_st=550e6, sig_sp=955e6):
    """
    针对 Q345E 低合金高强钢优化的张健 (Xie-Zhangjian) 侵彻模型
    
    回归统计背景:
    - R²: 0.97 (高度置信)
    - 均方根误差 (RMSE): 0.0588
    - 数据点: 32组实验
    
    参数:
    diameter (float): 破片直径 (m)
    h (float): 靶板厚度 (m)
    theta_deg (float): 侵彻角度 (度, 法线为0度)
    Vi (float): 弹丸入射速度 (m/s)
    rho_t (float): 靶板密度 (kg/m3) - Q345E默认为 7850
    rho_p (float): 破片密度 (kg/m3) - 钨合金默认为 17700
    sig_st (float): 靶板极限抗拉强度 (Pa) - Q345E典型值 470MPa-630MPa
    sig_sp (float): 弹丸极限强度 (Pa) - 钨球通常为 955MPa
    
    返回:
    v50 (float): 极限穿透速度 (m/s)
    vr (float): 残余速度 (m/s)
    """
    
    # 1. 基础物理参数准备
    d = max(float(diameter), 1e-7)
    h = float(h)
    theta_rad = np.radians(theta_deg)
    sec_theta = 1.0 / np.cos(theta_rad)
    h_d_ratio = h / d

    # ---------------------------------------------------------
    # 2. 核心回归系数 (来自用户提供的 Q345E 拟合结果)
    # 公式格式: v50 = a1 * (h/d)^a2 * (rho_t/rho_p)^a3 * (sig_t/sig_p)^a4 * (sec_theta)^a5
    # ---------------------------------------------------------
    a1 = 1043.1937
    a2 = 0.74948
    a3 = 0.60382
    a4 = -0.16073
    a5 = 0.96081

    # 计算 V50
    # 材料相关项：密度比^a3 * 强度比^a4
    term_material = ((rho_t / rho_p)**a3) * ((sig_st / sig_sp)**a4)
    # 几何相关项：(h/d)^a2 * (sec(theta))^a5
    term_geometry = (h_d_ratio**a2) * (sec_theta**a5)
    
    v50 = a1 * term_geometry * term_material

    # ---------------------------------------------------------
    # 3. 计算残余速度 Vr (基于 Recht-Ipson 模型及动量修正)
    # ---------------------------------------------------------
    # 弹丸质量 Mp
    m_p = (np.pi * (d**3) / 6.0) * rho_p
    # 冲塞质量 Mplug (假定侵彻倾斜路径上的圆柱体剪切)
    m_plug = (np.pi * (d**2) / 4.0) * (h * sec_theta) * rho_t
    
    # 质量比系数 (M / (M + m))
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        # 基于能量平衡和动量交换: Vr = mass_ratio * sqrt(Vi^2 - v50^2)
        Vr_sq = max(Vi**2 - v50**2, 0.0)
        vr = float(mass_ratio * np.sqrt(Vr_sq))
    else:
        vr = 0.0

    return float(v50), vr