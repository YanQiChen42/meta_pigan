import numpy as np
import pandas as pd
from .physics_models import carve_model, shijie_model, xie_zhangjian_model


def generate_dataset(num_samples=1000, models=('carve', 'shijie', 'xie'), seed=0):
    """Generate a dataset of input features X, meta index (material id), and labels Y (residual velocity).

    Feature order X columns (8):
      0: fragment diameter (m)
      1: plate thickness (m)
      2: initial velocity Vi (m/s)
      3: plate density rho_t (kg/m^3)
      4: plate yield (Pa)
      5: fragment density rho_p (kg/m^3)
      6: fragment yield (Pa) [may be unused by some models]
      7: impact angle (deg)

    Meta: material_id (int)
    Label: residual velocity Vr (m/s)
    """
    rng = np.random.default_rng(seed)

    # sampling ranges (adjustable)
    d_low, d_high = 0.005, 0.02      # m
    h_low, h_high = 0.002, 0.02      # m
    Vi_low, Vi_high = 100.0, 1500.0  # m/s
    rho_t_low, rho_t_high = 7700.0, 7900.0
    Y_t_low, Y_t_high = 200e6, 1600e6
    rho_p_low, rho_p_high = 15000.0, 18000.0
    Y_p_low, Y_p_high = 600e6, 1200e6
    theta_low, theta_high = 0.0, 45.0

    rows = []
    meta = []
    labels = []

    for _ in range(num_samples):
        d = float(rng.uniform(d_low, d_high))
        h = float(rng.uniform(h_low, h_high))
        Vi = float(rng.uniform(Vi_low, Vi_high))
        rho_t = float(rng.uniform(rho_t_low, rho_t_high))
        Y_t = float(rng.uniform(Y_t_low, Y_t_high))
        rho_p = float(rng.uniform(rho_p_low, rho_p_high))
        Y_p = float(rng.uniform(Y_p_low, Y_p_high))
        theta = float(rng.uniform(theta_low, theta_high))
        material_id = int(rng.integers(0, 10))

        # call each selected model and append a row per model
        if 'carve' in models:
            _, Vr = carve_model(d, h, Vi, rho_t=rho_t, Y_t=Y_t, rho_p=rho_p)
            rows.append([d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta])
            meta.append(material_id)
            labels.append(Vr)

        if 'shijie' in models:
            Vr = shijie_model(d, h, Vi, rho_t=rho_t, rho_p=rho_p)
            rows.append([d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta])
            meta.append(material_id)
            labels.append(Vr)

        if 'xie' in models:
            # xie model expects diameter, h, theta, Vi and material strengths
            _, Vr = xie_zhangjian_model(d, h, theta, Vi,
                                        rho_t=rho_t, rho_p=rho_p,
                                        sig_st=Y_t, sig_sp=Y_p)
            rows.append([d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta])
            meta.append(material_id)
            labels.append(Vr)

    X = np.array(rows, dtype=float)
    meta_arr = np.array(meta, dtype=int)
    Y = np.array(labels, dtype=float)

    # save CSVs for convenience
    df = pd.DataFrame(X, columns=['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta'])
    df['material_id'] = meta_arr
    df['Vr'] = Y

    out_csv = 'WarmUpData_generate/generated_physics_dataset.csv'
    df.to_csv(out_csv, index=False)

    return X, meta_arr, Y


if __name__ == '__main__':
    X, meta, Y = generate_dataset(num_samples=500, models=('carve', 'shijie', 'xie'), seed=42)
    print('Generated dataset shapes:', X.shape, meta.shape, Y.shape)
    print('Saved to WarmUpData_generate/generated_physics_dataset.csv')
