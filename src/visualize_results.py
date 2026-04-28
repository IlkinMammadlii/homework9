import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from src.config import CFG


# Put here the EXACT folder names that currently exist inside outputs/models
RUN_ORDER = [
    "baseline_cnn",
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "vit_b_16",
    "resnet18__loss_ce__aug_mixup"
]

RUN_DISPLAY = {
    "baseline_cnn": "Baseline CNN",
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "vit_b_16": "ViT-B/16",
    "resnet18__loss_ce__aug_traditional": "ResNet18 (CE + Traditional)",
    "resnet18__loss_ce__aug_mixup": "ResNet18 (CE + Mixup)",
    "resnet18__loss_focal__aug_traditional": "ResNet18 (Focal + Traditional)",
}


def get_run_dir(run_name: str, fold: int) -> Path:
    return CFG.MODELS_DIR / run_name / f"fold_{fold}"


def load_metrics(run_name: str, fold: int):
    path = get_run_dir(run_name, fold) / "test_metrics.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["run_name"] = run_name
    return data


def load_history(run_name: str, fold: int):
    path = get_run_dir(run_name, fold) / "training_history.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["run_name"] = run_name
    df["epoch_global"] = np.arange(1, len(df) + 1)
    return df


def load_predictions(run_name: str, fold: int):
    path = get_run_dir(run_name, fold) / "test_predictions.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def collect_summary(fold: int):
    rows = []
    for run_name in RUN_ORDER:
        metrics = load_metrics(run_name, fold)
        if metrics is not None:
            rows.append(metrics)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["model_display"] = df["run_name"].map(lambda x: RUN_DISPLAY.get(x, x))
    return df


def save_summary_csv(summary_df: pd.DataFrame, save_dir: Path):
    if summary_df.empty:
        return
    cols = [
        "run_name",
        "model_display",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc_ovr_macro"
    ]
    summary_df[cols].to_csv(save_dir / "summary_metrics.csv", index=False)


def plot_metrics_comparison(summary_df: pd.DataFrame, save_dir: Path):
    if summary_df.empty:
        print("[WARNING] No summary metrics found.")
        return

    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc_ovr_macro"
    ]

    labels = summary_df["model_display"].tolist()
    x = np.arange(len(labels))
    width = 0.15

    plt.figure(figsize=(12, 6))
    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, summary_df[metric].values, width=width, label=metric)

    plt.xticks(x + 2 * width, labels, rotation=20)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Comparison on Test Set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "metrics_comparison.png")
    plt.close()


def plot_top3_f1_accuracy(summary_df: pd.DataFrame, save_dir: Path):
    if summary_df.empty:
        return

    top_df = summary_df.sort_values("f1_macro", ascending=False).head(3).copy()
    labels = top_df["model_display"].tolist()
    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, top_df["accuracy"].values, width=width, label="accuracy")
    plt.bar(x + width / 2, top_df["f1_macro"].values, width=width, label="f1_macro")

    plt.xticks(x, labels, rotation=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Top 3 Models: Accuracy vs Macro F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "top3_accuracy_f1.png")
    plt.close()


def plot_training_curve_per_run(run_name: str, history_df: pd.DataFrame, save_dir: Path):
    if history_df is None or history_df.empty:
        return

    model_label = RUN_DISPLAY.get(run_name, run_name)
    transfer_epochs = (history_df["phase"] == "transfer_learning").sum()

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    axes[0].plot(history_df["epoch_global"], history_df["train_loss"], marker="o", label="train_loss")
    axes[0].plot(history_df["epoch_global"], history_df["val_loss"], marker="o", label="val_loss")
    axes[0].axvline(transfer_epochs + 0.5, linestyle="--", label="start fine-tuning")
    axes[0].set_title(f"{model_label} - Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history_df["epoch_global"], history_df["accuracy"], marker="o", label="val_accuracy")
    axes[1].plot(history_df["epoch_global"], history_df["f1_macro"], marker="o", label="val_f1_macro")
    axes[1].plot(history_df["epoch_global"], history_df["roc_auc_ovr_macro"], marker="o", label="val_roc_auc")
    axes[1].axvline(transfer_epochs + 0.5, linestyle="--", label="start fine-tuning")
    axes[1].set_title(f"{model_label} - Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    safe_name = run_name.replace("/", "_")
    plt.savefig(save_dir / f"training_curve_{safe_name}.png")
    plt.close()


def plot_validation_f1_comparison(histories: dict, save_dir: Path):
    plt.figure(figsize=(10, 6))
    plotted = False

    for run_name in RUN_ORDER:
        history_df = histories.get(run_name)
        if history_df is None or history_df.empty:
            continue

        plt.plot(
            history_df["epoch_global"],
            history_df["f1_macro"],
            marker="o",
            label=RUN_DISPLAY.get(run_name, run_name)
        )
        plotted = True

    if not plotted:
        print("[WARNING] No histories found for F1 comparison.")
        plt.close()
        return

    plt.title("Validation Macro F1 Across Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "validation_f1_comparison.png")
    plt.close()


def plot_confusion_panel(fold: int, save_dir: Path):
    image_paths = []
    titles = []

    for run_name in RUN_ORDER:
        cm_path = get_run_dir(run_name, fold) / "confusion_matrix.png"
        if cm_path.exists():
            image_paths.append(cm_path)
            titles.append(RUN_DISPLAY.get(run_name, run_name))

    if not image_paths:
        print("[WARNING] No confusion_matrix.png files found.")
        return

    n = len(image_paths)
    cols = 2
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for i, (img_path, title) in enumerate(zip(image_paths, titles)):
        img = Image.open(img_path)
        axes[i].imshow(img)
        axes[i].set_title(title)
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(save_dir / "confusion_matrix_panel.png")
    plt.close()


def plot_roc_curve_for_run(run_name: str, preds_df: pd.DataFrame, save_dir: Path):
    if preds_df is None or preds_df.empty:
        return

    prob_cols = [f"prob_{c}" for c in CFG.CLASSES]
    missing = [c for c in prob_cols if c not in preds_df.columns]
    if missing:
        print(f"[WARNING] Missing probability columns for {run_name}: {missing}")
        return

    y_true = preds_df["y_true"].values
    y_prob = preds_df[prob_cols].values

    y_true_bin = label_binarize(y_true, classes=list(range(CFG.NUM_CLASSES)))

    plt.figure(figsize=(8, 6))
    for class_idx, class_name in enumerate(CFG.CLASSES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, class_idx], y_prob[:, class_idx])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_name} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"ROC Curves - {RUN_DISPLAY.get(run_name, run_name)}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()

    safe_name = run_name.replace("/", "_")
    plt.savefig(save_dir / f"roc_{safe_name}.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    save_dir = CFG.PLOTS_DIR / "report_visuals" / f"fold_{args.fold}"
    save_dir.mkdir(parents=True, exist_ok=True)

    summary_df = collect_summary(args.fold)
    if summary_df.empty:
        print("[ERROR] No test_metrics.json files found.")
        print("Check your RUN_ORDER names against the real folder names inside outputs/models.")
        return

    summary_df = summary_df.sort_values(
        by="run_name",
        key=lambda s: s.map({m: i for i, m in enumerate(RUN_ORDER)})
    )

    save_summary_csv(summary_df, save_dir)
    plot_metrics_comparison(summary_df, save_dir)
    plot_top3_f1_accuracy(summary_df, save_dir)

    histories = {}
    for run_name in RUN_ORDER:
        history_df = load_history(run_name, args.fold)
        histories[run_name] = history_df
        plot_training_curve_per_run(run_name, history_df, save_dir)

    plot_validation_f1_comparison(histories, save_dir)
    plot_confusion_panel(args.fold, save_dir)

    for run_name in RUN_ORDER:
        preds_df = load_predictions(run_name, args.fold)
        plot_roc_curve_for_run(run_name, preds_df, save_dir)

    print(f"\nAll visuals saved to:\n{save_dir}")


if __name__ == "__main__":
    main()  