import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

F = 'test_results_comparison.csv'
OUT_SUM = 'analysis_summary.txt'

print('Loading', F)
df = pd.read_csv(F, encoding='utf-8-sig')
print('Rows:', len(df))

required_cols = ['Vr', 'Vr_Predicted', 'Residual', 'AbsError', 'Vi', 'material_id']
for c in required_cols:
    if c not in df.columns:
        print('Warning: missing column', c)

res = df['Residual'].values
abs_err = df['AbsError'].values
true = df['Vr'].values
pred = df['Vr_Predicted'].values

with open(OUT_SUM, 'w', encoding='utf-8') as f:
    f.write(f'Rows: {len(df)}\n')
    f.write('Overall residual stats:\n')
    f.write(f' Mean bias = {np.mean(res):.3f} m/s\n')
    f.write(f' Median bias = {np.median(res):.3f} m/s\n')
    f.write(f' Std residual = {np.std(res):.3f} m/s\n')
    f.write(f' RMSE = {np.sqrt(np.mean(res**2)):.3f} m/s\n')
    try:
        r2 = r2_score(true, pred)
        f.write(f' R2 = {r2:.4f}\n')
    except Exception:
        f.write(' R2: failed\n')

    # Top errors
    f.write('\nTop 10 absolute errors:\n')
    top10 = df.sort_values('AbsError', ascending=False).head(10)
    f.write(top10.to_string(index=False))

    # Residual vs Vi correlation
    if 'Vi' in df.columns:
        vi = df['Vi'].values
        corr = np.corrcoef(vi, res)[0,1]
        f.write(f'\n\nCorrelation(Residual, Vi) = {corr:.4f}\n')

    # Per-material stats
    if 'material_id' in df.columns:
        f.write('\nPer-material summary:\n')
        for mid, g in df.groupby('material_id'):
            f.write(f' Material {mid}: n={len(g)} MeanBias={g.Residual.mean():.3f} RMSE={np.sqrt((g.Residual**2).mean()):.3f}\n')

print('Writing summary to', OUT_SUM)

# Plots
plt.figure(figsize=(6,4))
plt.scatter(df['Vi'], res, s=8, alpha=0.4)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Vi (m/s)')
plt.ylabel('Residual (Pred - True) (m/s)')
plt.title('Residual vs Vi')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('residual_vs_Vi.png', dpi=200)
plt.close()

# Binned mean residual by Vi
if 'Vi' in df.columns:
    bins = np.linspace(df['Vi'].min(), df['Vi'].max(), 7)
    df['Vi_bin'] = pd.cut(df['Vi'], bins)
    mean_by_bin = df.groupby('Vi_bin')['Residual'].mean()

    plt.figure(figsize=(6,4))
    mean_by_bin.plot(kind='bar', color='#2c3e50', alpha=0.8)
    plt.ylabel('Mean Residual (m/s)')
    plt.title('Mean Residual by Vi bin')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('mean_residual_by_Vi_bin.png', dpi=200)
    plt.close()

# Boxplot by material
if 'material_id' in df.columns:
    plt.figure(figsize=(6,4))
    df.boxplot(column='Residual', by='material_id')
    plt.suptitle('')
    plt.title('Residual by Material')
    plt.xlabel('material_id')
    plt.ylabel('Residual (m/s)')
    plt.tight_layout()
    plt.savefig('residual_by_material.png', dpi=200)
    plt.close()

print('Plots saved: residual_vs_Vi.png, mean_residual_by_Vi_bin.png, residual_by_material.png')
print('Done')
