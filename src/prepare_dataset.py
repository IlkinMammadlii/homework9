from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import CFG
from src.utils import set_seed


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_rows(split_dir: Path, split_name: str):
    rows = []

    if not split_dir.exists():
        raise FileNotFoundError(f"Missing folder: {split_dir}")

    for class_name in CFG.CLASSES:
        class_dir = split_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        class_idx = CFG.CLASS_TO_IDX[class_name]

        for img_path in class_dir.rglob("*"):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            rows.append({
                "image_path": str(img_path.resolve()),
                "class_name": class_name,
                "target": class_idx,
                "original_split": split_name,
                "split": "trainval" if split_name == "Training" else "test",
                "fold": -1
            })

    return rows


def add_folds(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    trainval_df = df[df["split"] == "trainval"].copy().reset_index()

    skf = StratifiedKFold(
        n_splits=CFG.N_FOLDS,
        shuffle=True,
        random_state=CFG.SEED
    )

    for fold, (_, val_idx) in enumerate(skf.split(trainval_df, trainval_df["target"])):
        original_indices = trainval_df.loc[val_idx, "index"].tolist()
        df.loc[original_indices, "fold"] = fold

    return df


def main():
    set_seed(CFG.SEED)

    CFG.DATA_DIR.mkdir(parents=True, exist_ok=True)
    CFG.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CFG.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CFG.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    CFG.PREDS_DIR.mkdir(parents=True, exist_ok=True)
    CFG.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    rows.extend(collect_rows(CFG.TRAIN_DIR, "Training"))
    rows.extend(collect_rows(CFG.TEST_DIR, "Testing"))

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No images found in dataset.")

    df = add_folds(df)
    df.to_csv(CFG.METADATA_PATH, index=False)

    print(f"Saved metadata to: {CFG.METADATA_PATH}")
    print(df.head())

    print("\nClass distribution overall:")
    print(df["class_name"].value_counts())

    print("\nClass distribution by split:")
    print(pd.crosstab(df["split"], df["class_name"]))

    print("\nFold distribution on trainval:")
    print(df[df["split"] == "trainval"]["fold"].value_counts().sort_index())

    print("\nClass distribution by fold:")
    for fold in range(CFG.N_FOLDS):
        fold_df = df[(df["split"] == "trainval") & (df["fold"] == fold)]
        print(f"\nFold {fold}:")
        print(fold_df["class_name"].value_counts())


if __name__ == "__main__":
    main()