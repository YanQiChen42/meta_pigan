import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

# 设置绘图支持中文（根据环境可选）
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

# %% 1. 输入参数设置 (参考刘铁磊24页示例)
E = 206e9          # 杨氏模量 (Pa)
Y = 235e6          # 屈服强度 (Pa)
n_val = 0.22       # 应变硬化指数 (注意避开内置关键词 n)
nu = 0.20          # 泊松比
rho_t = 7830.0     # 靶材密度 (kg/m^3)
K = E / (3 * (1 - 2 * nu)) # 体变模量

# 弹丸属性 (球形弹丸)
rho_p = 17700.0    # 弹丸密度 (钨合金, kg/m^3)
a = 0.004          # 弹丸半径 (m)
mu = 0.02          # 滑动摩擦系数

# 侵彻工况
h = 0.008          # 靶板厚度 (m)
Vi = 901.0         # 撞击速度 (m/s)

# %% 2. 基础物理量计算
cp = np.sqrt(Y / rho_t) 

# 计算无量纲空腔界面速度 gamma
gamma = np.sqrt((2 * (1 + nu) * Y) / (np.sqrt(3) * E))

# 计算积分项 I(gamma) 
# 虽然 MATLAB 代码中 As 的公式后来被重写为不含积分的版本，这里仍保留积分实现备查
def fun_I(x):
    return ((-np.log(x))**n_val) / (1 - x)

# quad 返回 (积分结果, 误差)
I_gamma, _ = quad(fun_I, 1e-9, 1 - gamma**2) # 避免 log(0)，下限设为极小值

# %% 3. 计算 As 和 Bs (无量纲应力系数)
# 采用 MATLAB 代码中生效的公式
As = (2.0/3.0) * (1 + np.log(2 * E / (3 * Y)))
Bs = 0.5 * ((1 + np.log(2)) / (1 - nu) + gamma**2 - 2 * np.log(gamma) - 1)

# %% 4. 转化为阻力系数 alpha_s 和 beta_s
alpha_s = np.pi * (a**2) * Y * As * (1 + mu * np.pi / 2)
beta_s = np.pi * (a**2) * rho_t * Bs * (0.5 + mu * np.pi / 8)

# 弹丸质量
m = (4.0/3.0) * rho_p * np.pi * (a**3)

# %% 5. 计算弹道极限速度 Vbl 和残余速度 Vr
Vbl = np.sqrt((alpha_s / beta_s) * (np.exp((2 * beta_s * h) / m) - 1))

if Vi <= Vbl:
    Vr = 0.0
    print('撞击速度低于弹道极限，未穿透。')
else:
    # Vr^2 = (Vi^2 + alpha/beta)*exp(-2*beta*h/m) - alpha/beta
    Vr_sq = (Vi**2 + alpha_s/beta_s) * np.exp(-(2 * beta_s * h) / m) - (alpha_s/beta_s)
    Vr = np.sqrt(max(0, Vr_sq))

# %% 6. 结果输出
print('----------- 模拟结果 -----------')
print(f'弹道极限速度 Vbl: {Vbl:.2f} m/s')
print(f'撞击速度 Vi:     {Vi:.2f} m/s')
print(f'残余速度 Vr:     {Vr:.2f} m/s')
print('-------------------------------')

# %% 7. 绘制速度关系曲线
V_scan = np.linspace(0, 1500, 100)
Vr_plot = np.zeros_like(V_scan)

for i in range(len(V_scan)):
    v_tmp_sq = (V_scan[i]**2 + alpha_s/beta_s) * np.exp(-(2 * beta_s * h) / m) - (alpha_s/beta_s)
    if v_tmp_sq > 0:
        Vr_plot[i] = np.sqrt(v_tmp_sq)

plt.figure(figsize=(10, 6))
plt.plot(V_scan, Vr_plot, 'b-', linewidth=2, label='预测曲线')
plt.plot(Vi, Vr, 'ro', markersize=8, markerfacecolor='r', label='当前工况')
plt.xlabel('撞击速度 Vi (m/s)')
plt.ylabel('残余速度 Vr (m/s)')
plt.title('弹丸残余速度预测曲线 (球形弹丸侵彻)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()