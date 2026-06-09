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