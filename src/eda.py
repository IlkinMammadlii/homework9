import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

from src.config import CFG


def main():
    df = pd.read_csv(CFG.METADATA_PATH)

    widths = []
    heights = []

    for path in df["image_path"]:
        with Image.open(path) as img:
            widths.append(img.width)
            heights.append(img.height)

    df["width"] = widths
    df["height"] = heights
    df["pixels"] = df["width"] * df["height"]

    print("Dataset size:", len(df))
    print("\nClass distribution:")
    print(df["class_name"].value_counts())

    print("\nClass distribution by split:")
    print(pd.crosstab(df["split"], df["class_name"]))

    print("\nResolution statistics:")
    print(df[["width", "height", "pixels"]].describe())

    plt.figure(figsize=(8, 4))
    df["class_name"].value_counts().plot(kind="bar")
    plt.title("Overall Class Distribution")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CFG.PLOTS_DIR / "class_distribution.png")
    plt.close()

    split_class = pd.crosstab(df["split"], df["class_name"])
    split_class.plot(kind="bar", figsize=(9, 4))
    plt.title("Class Distribution by Split")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CFG.PLOTS_DIR / "class_distribution_by_split.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(df["width"], bins=20)
    plt.title("Width Distribution")
    plt.xlabel("Width")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(CFG.PLOTS_DIR / "width_distribution.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(df["height"], bins=20)
    plt.title("Height Distribution")
    plt.xlabel("Height")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(CFG.PLOTS_DIR / "height_distribution.png")
    plt.close()

    print(f"\nSaved plots to: {CFG.PLOTS_DIR}")


if __name__ == "__main__":
    main()