import numpy as np
import pandas as pd
import os
from physics_models import carve_model, shijie_model, xie_zhangjian_model

def generate_dataset(num_samples_per_task=800, seed=42):
    """
    生成针对特定材料组合的物理数据集。
    
    任务分配：
    - ID 0: 93W 钨合金球 -> 铝板 (Carve 模型)
    - ID 1: 不锈钢球 -> 铝板 (Carve 模型)  <-- 新增
    - ID 2: 93W 钨合金球 -> 高碳钢 (师姐模型)
    - ID 3: 93W 钨合金球 -> Q235 钢板 (谢张检模型)
    """
    rng = np.random.default_rng(seed)
    
    # 通用几何与工况采样范围
    d_range = (0.005, 0.015)      # 5mm - 15mm
    h_range = (0.004, 0.015)      # 4mm - 15mm
    Vi_range = (200.0, 1600.0)    # 200 - 1600 m/s
    theta_range = (0.0, 45.0)     # 0 - 45 度

    data_rows = []

    # --- 任务 0: 93W 钨合金球 -> 铝板 (Carve 模型) ---
    rho_p_93w, Y_p_93w = 17700.0, 1100e6
    rho_t_al, Y_t_al = 2700.0, 200e6
    for _ in range(num_samples_per_task):
        d, h, Vi, theta = rng.uniform(*d_range), rng.uniform(*h_range), rng.uniform(*Vi_range), rng.uniform(*theta_range)
        _, Vr = carve_model(d, h, Vi, rho_t=rho_t_al, Y_t=Y_t_al, rho_p=rho_p_93w, E=70e9, nu=0.33)
        data_rows.append({'d': d, 'h': h, 'Vi': Vi, 'rho_t': rho_t_al, 'Y_t': Y_t_al, 
                          'rho_p': rho_p_93w, 'Y_p': Y_p_93w, 'theta': theta, 'material_id': 0, 'Vr': Vr})

    # --- 任务 1: 不锈钢球 -> 铝板 (Carve 模型) ---
    # 不锈钢典型参数: rho=7900, Y=550MPa (相对于钨合金更轻、强度更低)
    rho_p_ss, Y_p_ss = 7900.0, 550e6
    for _ in range(num_samples_per_task):
        d, h, Vi, theta = rng.uniform(*d_range), rng.uniform(*h_range), rng.uniform(*Vi_range), rng.uniform(*theta_range)
        # 不锈钢球密度低，动能小，残余速度通常会明显低于钨球
        _, Vr = carve_model(d, h, Vi, rho_t=rho_t_al, Y_t=Y_t_al, rho_p=rho_p_ss, E=70e9, nu=0.33)
        data_rows.append({'d': d, 'h': h, 'Vi': Vi, 'rho_t': rho_t_al, 'Y_t': Y_t_al, 
                          'rho_p': rho_p_ss, 'Y_p': Y_p_ss, 'theta': theta, 'material_id': 1, 'Vr': Vr})

    # --- 任务 2: 93W 钨合金球 -> 高碳钢 (师姐模型) ---
    rho_t_hcs, Y_t_hcs = 7850.0, 850e6
    for _ in range(num_samples_per_task):
        d, h, Vi, theta = rng.uniform(*d_range), rng.uniform(*h_range), rng.uniform(*Vi_range), rng.uniform(*theta_range)
        # 修正：加上解包符号 _, 
        _, Vr = shijie_model(d, h, Vi, rho_t=rho_t_hcs, rho_p=rho_p_93w, tau0=450e6, n=0.12)
        data_rows.append({'d': d, 'h': h, 'Vi': Vi, 'rho_t': rho_t_hcs, 'Y_t': Y_t_hcs, 
                          'rho_p': rho_p_93w, 'Y_p': Y_p_93w, 'theta': theta, 'material_id': 2, 'Vr': Vr})
    # --- 任务 3: 93W 钨合金球 -> Q235 钢板 (谢张检模型) ---
    rho_t_q235, Y_t_q235 = 7850.0, 235e6
    for _ in range(num_samples_per_task):
        d, h, Vi, theta = rng.uniform(*d_range), rng.uniform(*h_range), rng.uniform(*Vi_range), rng.uniform(*theta_range)
        _, Vr = xie_zhangjian_model(d, h, theta, Vi, rho_t=rho_t_q235, rho_p=rho_p_93w, sig_st=400e6, sig_sp=Y_p_93w)
        data_rows.append({'d': d, 'h': h, 'Vi': Vi, 'rho_t': rho_t_q235, 'Y_t': Y_t_q235, 
                          'rho_p': rho_p_93w, 'Y_p': Y_p_93w, 'theta': theta, 'material_id': 3, 'Vr': Vr})

    # 构建与保存
    df = pd.DataFrame(data_rows)
    os.makedirs('WarmUpData_generate', exist_ok=True)
    out_path = 'WarmUpData_generate/multi_material_physics_dataset.csv'
    df.to_csv(out_path, index=False, encoding='gbk')
    
    print(f"数据生成成功！保存路径: {out_path}")
    print("各任务样本分布:")
    print(df['material_id'].value_counts().sort_index().rename({
        0: '铝板-93W(Carve)', 1: '铝板-不锈钢(Carve)', 2: '高碳钢-93W(Shijie)', 3: 'Q235-93W(Xie)'
    }))
    return df

if __name__ == '__main__':
    generate_dataset(num_samples_per_task=1000)