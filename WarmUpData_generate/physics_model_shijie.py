import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib.pyplot as plt# ===============================
# 1. 几何参数
a = 3e-3          # m, 弹丸半径
H_global = 8e-3   # m, 靶板厚度 (主程序中使用)
d = 2 * a

# ===============================
# 2. 材料参数 (22SiMn2TiB)
tau0 = 2.1e8      # Pa, 静态剪切强度
n = 0.18          # 应变硬化指数
rho_p = 17500     # kg/m^3, 钨合金
rho_t = 7830      # kg/m^3, 钢
Cv = 452          # J/(kg·K)
alpha = 7.0e-4    # 1/K, 热软化系数
beta = 0.9        # Taylor-Quinney 系数

# ===============================
# 3. Cowper–Symonds 参数
D = 1.0e4         # s^-1
q = 5.0

# ===============================
# 4. 质量与失效参数
M = (4/3) * np.pi * (a**3) * rho_p     # 弹丸质量
# 注意：MATLAB局部函数中H定义为4e-3，此处同步局部函数逻辑用于积分
H_local = 4e-3    
m = rho_t * np.pi * (a**2) * (0.5 * H_local) # plug 质量
gamma_f = ((1 - n) / n) * (H_global / d)

# ===============================
# ---- 局部函数：积分核 ----
def shear_integrand(gamma, V0):
    # 平均剪切应变率
    gamma_dot_m = ((1 - n) / n) * (M / (M + m)) * (V0 / a)
    
    # 率效应因子
    rate_factor = 1 + (gamma_dot_m / D)**(1 / q)
    
    # 热软化指数项系数
    C = (alpha * beta / (rho_t * Cv)) * rate_factor * (tau0 / (n + 1))
    
    # 积分项核心公式
    return (gamma**n) * rate_factor * np.exp(-C * (gamma**(n + 1)))

# ===============================
# 6. 剪切耗能函数 (V0 -> E)
def get_E_shear(V0):
    # 使用 scipy.integrate.quad 进行数值积分
    # 返回值为 (积分结果, 误差估算)，我们取第一个值 [0]
    integral_val, _ = quad(shear_integrand, 0, gamma_f, args=(V0,))
    
    coeff = (2 * np.pi * n * tau0 * (a**2) * H_global / (1 - n))
    return coeff * integral_val

# ===============================
# 7. 能量平衡函数 (用于求解 V50)
def energy_balance(V0):
    return 0.5 * M * (V0**2) - get_E_shear(V0)

# ===============================
# 8. 求解 V50 (极限穿透速度)
# brentq 是 scipy 中常用的求根方法，类似于 MATLAB 的 fzero
try:
    v50_result = brentq(energy_balance, 100, 1500)
    print(f"V50 = {v50_result:.1f} m/s")
except ValueError:
    print("在指定区间内未找到 V50，请检查参数设置。")

# ===============================
# 9. 计算并绘制残余速度曲线
V0_list = np.linspace(200, 1500, 60)
Vr_list = []

for V0 in V0_list:
    E = get_E_shear(V0)
    KE0 = 0.5 * M * (V0**2)
    
    if KE0 > E:
        Vr = np.sqrt(2 * (KE0 - E) / M)
    else:
        Vr = 0
    Vr_list.append(Vr)

# 绘图
plt.figure(figsize=(8, 5))
plt.plot(V0_list, Vr_list, linewidth=2, color='b', label='Residual Velocity')
plt.xlabel('Impact velocity $V_0$ (m/s)')
plt.ylabel('Residual velocity $V_r$ (m/s)')
plt.title('Impact Velocity vs Residual Velocity')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()