# data_generator.py
import os
import numpy as np
import pandas as pd
from physics_model import MatlabPhysicsEngine, MATERIAL_DIR_CONFIG

SEED = 2026
np.random.seed(SEED)

def generate_training_data_with_formulas(num_per_material=50000, output_dir='GeneratedData'):
    """
    通过直接调用复现后的 Python 物理公式对空间进行随机连续抽样，
    直接获取 5 种材料的物理数据，不进行任何插值。
    """
    engine = MatlabPhysicsEngine()
    data_rows = []
    rho_p = 17700.0   # 钨合金弹丸 SI 密度 (kg/m3)
    sig_sp = 955e6    # 弹丸 SI 强度 (Pa)

    print(f"正在启动 Python 物理公式生成器，生成 5 种材料的连续分布数据集...")
    
    for mat_id, config in MATERIAL_DIR_CONFIG.items():
        if mat_id not in engine.coef_cache or not engine.coef_cache[mat_id]:
            print(f"[Warning] 缺少材料 {config['name']} 对应的 mat 系数，跳过该材料。")
            continue
            
        print(f"直接计算公式数据中: {config['name']} ...")
        for _ in range(num_per_material):
            # 采用连续均匀分布随机抽样边界
            d = np.random.uniform(0.004, 0.011)        # 4mm - 11mm
            h = np.random.uniform(0.004, 0.012)        # 4mm - 12mm
            theta = np.random.uniform(0.0, 50.0)       # 0 - 50 deg
            vi = np.random.uniform(200.0, 1800.0)      # 弹丸入射速度 (m/s)

            v50, vr = engine.calculate_vr(mat_id, d, h, theta, vi, rho_p)
            
            data_rows.append({
                'd': d, 'h': h, 'Vi': vi, 'theta': theta,
                'material_name': config['name'], 'material_id': mat_id,
                'rho_t': config['pt'] * 1000.0, 'Y_t': config['st'] * 1e6, 
                'rho_p': rho_p, 'Y_p': sig_sp, 'Vr': vr
            })

    df = pd.DataFrame(data_rows)
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'ballistic_dataset.csv')
    df.to_csv(file_path, index=False, encoding='utf-8-sig')
    print(f"数据生成完成！文件成功保存在: {file_path}, 共计 {len(df)} 条样本。")
    return df

if __name__ == "__main__":
    generate_training_data_with_formulas(num_per_material=90000)