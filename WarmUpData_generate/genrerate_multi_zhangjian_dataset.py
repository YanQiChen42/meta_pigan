import numpy as np
import pandas as pd
import os

# ==========================================
# 1. 核心模型函数 (集成多材料拟合系数)
# ==========================================
def calculate_xie_zhangjian_universal(diameter, h, theta_deg, Vi, material_name, 
                                     rho_t, sig_st, rho_p=17700.0, sig_sp=955e6):
    """
    基于张健公式的通用生成函数
    coeffs 字典里存放了之前针对各材料拟合出的 a1-a5
    """
    d = max(float(diameter), 1e-7)
    h_val = float(h)
    theta_rad = np.radians(theta_deg)
    sec_theta = 1.0 / np.cos(theta_rad)
    h_d_ratio = h_val / d

    # 映射材料系数 (基于之前 MATLAB 回归所得结果)
    coeffs = {
        '22SiMn2TiB': [1006.4354, 0.7594, 0.57954, -0.13900, 0.94092],
        'Q345E':      [1043.1937, 0.74948, 0.60382, -0.16073, 0.96081],
        'Q235A':      [1078.9612, 0.87047, 0.63779, -0.09968, 0.77184],
        '2A12':       [1026.2234, 0.76218, 0.58868, -0.12750, 0.89527],
        '2pi_Armor':  [1053.2306, 1.16890, 0.61260, 5.47e-05, 0.95967]
    }
    
    a = coeffs[material_name]
    
    # 计算 V50
    term_mat = ((rho_t / rho_p)**a[2]) * ((sig_st / sig_sp)**a[3])
    v50 = a[0] * (h_d_ratio**a[1]) * term_mat * (sec_theta**a[4])

    # 计算残余速度 Vr
    m_p = (np.pi * d**3 / 6.0) * rho_p
    m_plug = (np.pi * d**2 / 4.0) * (h_val * sec_theta) * rho_t
    mass_ratio = m_p / (m_p + m_plug)

    if Vi > v50:
        Vr = mass_ratio * np.sqrt(np.maximum(Vi**2 - v50**2, 0.0))
    else:
        Vr = 0.0

    return float(v50), float(Vr)

# ==========================================
# 2. 自动化生成逻辑
# ==========================================
def generate_dataset(num_per_material=500, seed=2026):
    rng = np.random.default_rng(seed)
    
    # 定义 5 种材料及其物理参数 (参考图片数据)
    # material_id 用于后续机器学习 ID
    materials = [
        # name, rho_t, sig_st, id
        ('22SiMn2TiB', 7780.0, 1540.9e6, 0),
        ('Q345E',      7850.0, 518.0e6,  1),
        ('Q235A',      7850.0, 451.7e6,  2),
        ('2A12',       2785.0, 465.0e6,  3),
        ('2pi_Armor',  7850.0, 1650.0e6, 4)
    ]
    
    data_rows = []
    
    # 钨球参数固定
    rho_p = 17700.0
    sig_sp = 955e6

    print(f"正在生成多材料数据集 (共 {len(materials) * num_per_material} 条)...")

    for mat_name, rt, st, mid in materials:
        for _ in range(num_per_material):
            # 随机采样工况范围 (模拟图片中常见的实验范围)
            d = rng.uniform(0.005, 0.012)        # 直径 5-12mm
            h = rng.uniform(0.002, 0.020)        # 靶厚 2-20mm
            theta = rng.uniform(0, 60.0)         # 倾角 0-60度
            vi = rng.uniform(400.0, 1800.0)      # 初速 400-1800 m/s

            v50, vr = calculate_xie_zhangjian_universal(d, h, theta, vi, mat_name, rt, st, rho_p, sig_sp)
            
            data_rows.append({
                'd': d,
                'h': h,
                'Vi': vi,
                'theta': theta,
                'material_name': mat_name,
                'material_id': mid,
                'rho_t': rt,
                'Y_t': st,
                'rho_p': rho_p,
                'Y_p': sig_sp,
                'V50_theory': v50,
                'Vr': vr
            })

    # 创建 DataFrame
    df = pd.DataFrame(data_rows)
    
    # 保存结果
    output_dir = 'GeneratedData'
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'multi_material_ballistic_dataset.csv')
    df.to_csv(file_path, index=False, encoding='utf-8-sig')
    
    print(f"数据生成完成！保存至: {file_path}")
    print("\n--- 各材料 V50 平均值分布 ---")
    print(df.groupby('material_name')['V50_theory'].mean())
    return df

# ==========================================
# 3. 运行程序
# ==========================================
if __name__ == '__main__':
    generate_dataset(5000)