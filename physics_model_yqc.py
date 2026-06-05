import numpy as np
import math
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib.pyplot as plt
#辅助数据生成

#q235 侵彻计算(师姐论文)
#师姐论文公式参考：https://www.tandfonline.com/doi/full/10.1080/15397730903415892
## ===============================
# 1. 几何参数
a = 3e-3        # m, 弹丸半径
H = 8e-3          # m, 靶板厚度
d = 2*a

## ===============================
# 2. 材料参数（22SiMn2TiB 合理量级）
tau0 = 2.1e8      # Pa, 静态剪切强度  参数不对
n = 0.18           # 应变硬化指数

rho_p = 17500     # kg/m^3, 钨合金
rho_t = 7830      # kg/m^3, 钢

Cv = 452          # J/(kg·K)
alpha = 7.0e-4    # 1/K, 热软化系数
beta = 0.9        # Taylor-Quinney 实验出来的

## ===============================
# 3. Cowper–Symonds 参数
D = 1.0e4   # s^-1
q = 5.0

## ===============================
# 4. 质量
M = 4/3*math.pi*a^3*rho_p      # 弹丸质量
m = rho_t*math.pi*a^2*(0.5*H) # plug 质量 (Pm = 0.5H)

## ===============================
# 5. 极限剪切应变
gamma_f = (1-n)/n * H/d;

## ===============================
# 6. 剪切耗能函数（V0 → E）
E_shear = @(V0) ...
    (2*pi*n*tau0*a^2*H/(1-n)) .* ...
    integral(@(gamma) shear_integrand(gamma, V0), ...
             0, gamma_f, 'RelTol',1e-6,'AbsTol',1e-9);

## ===============================
# 7. 能量平衡函数
energy_balance = @(V0) 0.5*M*V0.^2 - E_shear(V0);

## ===============================
# 8. 求解 V50
V50 = fzero(energy_balance, [100 1500]);
#铝板 侵彻计算（圆柱膨胀理论）

#22SiMn2TiB 侵彻计算 （张健论文)


