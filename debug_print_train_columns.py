from visualize import load_data
from config import TRAIN_CSV_PATH, TEST_CSV_PATH, META_PHYSICAL_FEATURES

df = load_data(TRAIN_CSV_PATH, TEST_CSV_PATH)
print('Columns:', list(df.columns))
print('\nFirst 5 rows:')
print(df.head().to_string())
print('\nExpected META_PHYSICAL_FEATURES:', META_PHYSICAL_FEATURES)
print('Columns present for expected features:')
for c in META_PHYSICAL_FEATURES:
    print(c, ':', c in df.columns)
