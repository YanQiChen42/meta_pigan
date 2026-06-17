# config.py
"""
Meta-PIGAN 配置文件 - 适配 93W 多材料侵彻任务
"""

# ===== 数据路径 =====
# 物理合成数据 (用于 Warm-up)
PHYSICS_DATA_PATH = './WarmUpData_generate/multi_material_physics_dataset.csv'
# 真实实验数据 (用于 Fine-tune)
TRAIN_CSV_PATH = './WarmUpData_generate/multi_material_physics_dataset.csv'
TEST_CSV_PATH =  './WarmUpData_generate/multi_material_physics_dataset.csv'
MIN_MAX_PATH = 'min_max_values.csv'

# ===== 输出路径 =====
OUTPUT_DIR = './generate_data/'
MODEL_OUTPUT_DIR = './saved_models/'
LOG_DIR = './training_logs/'

# ===== 随机种子 =====
RANDOM_SEED = 2026

# ===== 特征与标签 (必须与 CSV 表头一致) =====
# 更新为 8 个物理特征列
IMPACT_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
META_PHYSICAL_FEATURES = ['d', 'h', 'Vi', 'rho_t', 'Y_t', 'rho_p', 'Y_p', 'theta']
# 标签改为靶后速度
LABEL_FEATURE = 'Vr'
# 元特征列
MATERIAL_ID_FEATURE = 'material_id'

# ===== 模型维度定义 (关键) =====
LATENT_DIM = 1         # 随机噪声维度
PHYSICAL_DIM = 8        # 物理工况维度 (d, h, Vi, rho_t, Y_t, rho_p, Y_p, theta)
META_DIM = 4            # 材料 Embedding 维度
NUM_MATERIALS = 10       # 材料种类总数 (0:铝-93W, 1:铝-SS, 2:高碳钢, 3:Q235)

# ===== 物理约束参数 =====
# 物理容忍度。0.1 代表允许物理公式有 10% 左右的偏差。
# 越小模型越死板地遵守公式，越大模型越灵活地拟合实验。
KAPPA_PHYSICS = 1 

# ===== 网络结构 =====
GENERATOR_HIDDEN_DIMS = [128, 256, 128, 64]
DISCRIMINATOR_HIDDEN_DIMS = [128, 256, 128, 64]

# ===== 训练超参数 =====
WARMUP_EPOCHS = 3000    # 第一阶段：混合数据训练
FINE_TUNE_EPOCHS = 2000 # 第二阶段：纯实验数据训练
BATCH_SIZE = 32
LEARNING_RATE_G = 3e-4
LEARNING_RATE_D = 1e-4  # 判别器通常稍微慢一点，防止太快击败生成器

# ===== 设备 =====
DEVICE = 'cuda' # 或 'cpu'

# ===== 生成参数 =====
NUM_GENERATE_SAMPLES = 500
output_scale = 1000