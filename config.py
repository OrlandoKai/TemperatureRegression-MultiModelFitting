# 训练配置
LEARNING_RATE = 1e-2
EPOCHS = 2000
PRINT_INTERVAL = 100

# 数据
NORMALIZE_SCALE = 0.1

# 实验配置
DEFAULT_MODEL = "all"
TEST_RATIO = 0.2
VAL_RATIO = 0.1
RANDOM_SEED = 42
HIDDEN_SIZE = 16
SAVE_DIR = "outputs"

# 不同模型的默认学习率（可被命令行参数覆盖）
LINEAR_LR = 1e-2
POLY2_LR = 1e-3
POLY3_LR = 5e-4
MLP_LR = 1e-2

# 训练控制
PATIENCE = 100
MIN_DELTA = 1e-4
CHECKPOINT_NAME = "best_model.pth"
LOG_NAME = "train.log"
DEVICE = "auto"

