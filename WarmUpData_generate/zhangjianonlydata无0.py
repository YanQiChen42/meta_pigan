import numpy as np
import pandas as pd
import os
from physics_models import xie_zhangjian_model

def generate_warmup_data_xie(num_samples=2000, seed=2026):
    rng = np.random.default_rng(seed)
    
    # --- 1. 固定材料参数 (22SiMn2TiB 钢 & 93W 钨球) ---
    rho_t_fixed = 7850.0          # kg/m^3
    sig_st_fixed = 1516.5 * 1e6   # 极限强度 Pa
    rho_p_fixed = 17700.0         # kg/m^3
    sig_sp_fixed = 1100.0 * 1e6   # 弹丸强度 Pa
    material_id = 2               # 对应你代码中的高碳钢/高强钢 ID

    # --- 2. 设定采样范围 (在给定点附近波动) ---
    # 直径 d: 8mm 附近 (5mm - 12mm)
    d_range = (0.005, 0.012)
    # 厚度 h: 8.2mm 附近 (4mm - 15mm)
    h_range = (0.004, 0.015)
    # 入射速度 Vi: 680 m/s 附近 (300m/s - 1500m/s) 涵盖从不穿透到高速穿透
    vi_range = (300.0, 900.0)
    # 角度 theta: 20度附近 (0度 - 45度)
    theta_range = (0.0, 45.0)

    data_rows = []

    print(f"正在基于张健公式生成 {num_samples} 条 Warm-up 数据...")

    # 为了保证最终数据集中不包含 Vr==0 的样本，使用循环直到收集到目标样本数
    max_attempts = num_samples * 10
    attempts = 0
    while len(data_rows) < num_samples and attempts < max_attempts:
        attempts += 1
        # 随机采样工况
        d = rng.uniform(*d_range)
        h = rng.uniform(*h_range)
        vi = rng.uniform(*vi_range)
        theta = rng.uniform(*theta_range)

        # 调用张健模型计算理论值 (返回: v50, vr)
        _, vr = xie_zhangjian_model(
            diameter=d,
            h=h,
            theta_deg=theta,
            Vi=vi,
            rho_t=rho_t_fixed,
            rho_p=rho_p_fixed,
            sig_st=sig_st_fixed,
            sig_sp=sig_sp_fixed
        )

        # 过滤掉 Vr 等于 0 的样本（视为未穿透），只保存 Vr>0 的数据
        if vr is None:
            continue
        if vr <= 1e-6:
            continue
        # 过滤掉过大的残余速度样本（例如 Vr > 700 m/s）
        if vr > 700.0:
            continue

        # 组装并保存样本
        data_rows.append({
            'd': d,
            'h': h,
            'Vi': vi,
            'rho_t': rho_t_fixed,
            'Y_t': sig_st_fixed,
            'rho_p': rho_p_fixed,
            'Y_p': sig_sp_fixed,
            'theta': theta,
            'material_id': material_id,
            'Vr': vr
        })

    if len(data_rows) < num_samples:
        print(f"警告：在 {max_attempts} 次尝试后仅收集到 {len(data_rows)} 个 Vr>0 的样本，建议放宽采样范围或增加 max_attempts。")
    print(f"采样尝试总数: {attempts}, 最终收集: {len(data_rows)} 样本 (Vr<=700)")

    # --- 3. 保存数据 ---
    # 保持列顺序与训练/预处理管线一致
    cols = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta', 'material_id', 'Vr']
    df = pd.DataFrame(data_rows, columns=cols)
    
    # 确保目录存在
    os.makedirs('WarmUpData_generate', exist_ok=True)
    # 注意：训练脚本默认读取 'WarmUpData_generate/multi_material_physics_dataset.csv'
    # 为避免不一致，保存为该默认文件名（如果需要保留历史版本，可改名）
    out_path = 'WarmUpData_generate/multi_material_physics_dataset.csv'
    
    # 使用 utf-8-sig 确保 Excel 打开不乱码
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    
    print(f"成功生成数据！")
    print(f"保存路径: {out_path}")
    print(f"数据统计:\n{df[['Vi', 'Vr']].describe()}")
    return df

if __name__ == '__main__':
    generate_warmup_data_xie(10000)