from pathlib import Path
import torch


class CFG:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"
    TRAIN_DIR = RAW_DIR / "Training"
    TEST_DIR = RAW_DIR / "Testing"
    METADATA_PATH = DATA_DIR / "metadata.csv"

    OUTPUT_DIR = PROJECT_ROOT / "outputs"
    MODELS_DIR = OUTPUT_DIR / "models"
    PLOTS_DIR = OUTPUT_DIR / "plots"
    PREDS_DIR = OUTPUT_DIR / "predictions"
    REPORTS_DIR = OUTPUT_DIR / "reports"

    CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
    CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
    IDX_TO_CLASS = {i: name for i, name in enumerate(CLASSES)}
    NUM_CLASSES = len(CLASSES)

    SEED = 42
    IMG_SIZE = 224
    BATCH_SIZE = 16
    NUM_WORKERS = 0   # safer on Windows
    N_FOLDS = 5

    FREEZE_EPOCHS = 3
    FINETUNE_EPOCHS = 5

    LR_HEAD = 1e-3
    LR_FINETUNE = 1e-4
    WEIGHT_DECAY = 1e-4

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"