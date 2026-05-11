import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_DIR         = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")
CHECKPOINT_DIR  = os.path.join(BASE_DIR, "checkpoints")

TRAIN_DIR       = os.path.join(PROCESSED_DIR, "train")
VAL_DIR         = os.path.join(PROCESSED_DIR, "val")
TEST_DIR        = os.path.join(PROCESSED_DIR, "test")

BEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "best_model.pth")

# ── Classes ────────────────────────────────────────────────────────────────────
# Filter to 26 letter classes only (drop 'del', 'nothing', 'space')
CLASSES = [chr(ord('A') + i) for i in range(26)]   # ['A', 'B', ..., 'Z']
NUM_CLASSES = len(CLASSES)                           # 26

# ── Image ──────────────────────────────────────────────────────────────────────
IMG_SIZE    = 64        # pixels (square)
IMG_CHANNELS = 3        # RGB

# ── Training ───────────────────────────────────────────────────────────────────
BATCH_SIZE    = 64
NUM_EPOCHS    = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4

# Train / val / test split ratios (applied to raw per-class images)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15      # remainder

# ── Augmentation ───────────────────────────────────────────────────────────────
FLIP_PROB          = 0.5
ROTATION_DEGREES   = 15
BRIGHTNESS_JITTER  = 0.3
CONTRAST_JITTER    = 0.2

# ── Hardware ───────────────────────────────────────────────────────────────────
NUM_WORKERS = 4         # DataLoader workers; set 0 on Windows if pickling errors

# ── Misc ───────────────────────────────────────────────────────────────────────
RANDOM_SEED  = 42
LOG_INTERVAL = 10       # print loss every N batches
