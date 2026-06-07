import numpy as np

def calculate_penetration(h, d, theta_deg, Vi, rho_t=7783, rho_p=17700, sig_st=1540e6, sig_sp=955e6):
    """
    根据张健(2022)论文公式计算极限贯穿速度及剩余速度
    
    参数:
    h: 靶板厚度 (m)
    d: 钨球直径 (m)
    theta_deg: 撞击着角 (度), 0度为法向撞击
    Vi: 初始撞击速度 (m/s)
    rho_t: 靶板密度 (kg/m3), 22SiMn2TiB 约为 7783
    rho_p: 弹丸密度 (kg/m3), 93W 约为 17700
    sig_st: 靶板极限强度 (Pa), 论文表2均值约为 1540 MPa
    sig_sp: 弹丸极限强度 (Pa), 论文表1约为 955 MPa
    """
    
    # 1. 基础参数准备
    theta_rad = np.radians(theta_deg)
    h_d_ratio = h / d
    sec_theta = 1.0 / np.cos(theta_rad)
    
    # 2. 计算极限贯穿速度 v50 (分段公式 - 论文公式5)
    # 项 A: (rho_t / rho_p)^0.7 * (sig_st / sig_sp)^0.15
    term_material = ((rho_t / rho_p)**0.7) * ((sig_st / sig_sp)**0.15)
    
    if 0.56 <= h_d_ratio <= 1.00:
        v50 = 1001 * (h_d_ratio**0.96) * term_material * (sec_theta**0.98)
    elif 1.00 < h_d_ratio <= 2.00:
        v50 = 1022 * (h_d_ratio**1.23) * term_material * (sec_theta**0.85)
    else:
        # 超出公式定义范围，给出警告但继续计算
        print(f"警告: 厚径比 h/d={h_d_ratio:.2f} 超出公式适用范围(0.56-2.00)")
        v50 = 1022 * (h_d_ratio**1.23) * term_material * (sec_theta**0.85)

    # 3. 计算剩余速度 Vr
    # 采用 Recht-Ipson 能量守恒模型简化形式: Vr = sqrt(Vi^2 - V50^2)
    # 对于高硬度钢的剪切冲塞，通常不考虑弹丸质量损失（论文指出800m/s内质量几乎无损）
    if Vi > v50:
        Vr = np.sqrt(Vi**2 - v50**2)
    else:
        Vr = 0.0
        
    return v50, Vr

# --- 示例计算 ---
h_test = 0.008       # 8mm 靶板
d_test = 0.01106     # 11.06mm 钨球
theta_test = 20      # 20度着角
Vi_test = 800        # 撞击速度 800m/s

v50, vr = calculate_penetration(h_test, d_test, theta_test, Vi_test)

print(f"--- 计算结果 ---")
print(f"极限贯穿速度 v50: {v50:.2f} m/s")
print(f"撞击速度 Vi:     {Vi_test:.2f} m/s")
print(f"剩余速度 Vr:     {vr:.2f} m/s")