import torch


# ============================================
# Project Paths
# ============================================

DATA_DIR = "data"

MODEL_DIR = "models"

RESULTS_DIR = "results"

OUTPUT_DIR = "outputs"

EXAMPLE_DIR = "examples/input"


# ============================================
# Dataset Configuration
# ============================================

IMAGE_SIZE = 224

NUM_CLASSES = 10


# CIFAR-10 class names
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


# ============================================
# Vision Transformer Configuration
# ============================================

PATCH_SIZE = 16

EMBEDDING_DIM = 256

NUM_HEADS = 8

NUM_LAYERS = 6

MLP_DIM = 1024

DROPOUT = 0.1


# ============================================
# Training Configuration
# ============================================

BATCH_SIZE = 32

EPOCHS = 3

LEARNING_RATE = 0.0003

WEIGHT_DECAY = 0.01


# ============================================
# Device
# ============================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================
# Random Seed
# ============================================

SEED = 42