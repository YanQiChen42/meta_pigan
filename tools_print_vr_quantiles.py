import pandas as pd

if __name__=='__main__':
    df = pd.read_csv('WarmUpData_generate/multi_material_physics_dataset.csv', encoding='utf-8-sig')
    print('Train Vr quantiles:')
    print(df['Vr'].quantile([0,0.01,0.1,0.5,0.9,0.99,1.0]))
