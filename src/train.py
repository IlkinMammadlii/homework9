import argparse
import json
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.config import CFG
from src.dataset import BrainTumorDataset
from src.models import get_model, freeze_backbone, unfreeze_all
from src.losses import FocalLossMultiClass
from src.utils import set_seed, compute_metrics_multiclass, mixup_data, cutmix_data


def get_loaders(df, fold, img_size, batch_size):
    train_df = df[(df["split"] == "trainval") & (df["fold"] != fold)].copy()
    val_df = df[(df["split"] == "trainval") & (df["fold"] == fold)].copy()
    test_df = df[df["split"] == "test"].copy()

    train_ds = BrainTumorDataset(train_df, img_size=img_size, train=True)
    val_ds = BrainTumorDataset(val_df, img_size=img_size, train=False)
    test_ds = BrainTumorDataset(test_df, img_size=img_size, train=False)

    class_counts = train_df["target"].value_counts().sort_index()
    weights_map = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = train_df["target"].map(weights_map).values

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=CFG.NUM_WORKERS
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS
    )

    return train_loader, val_loader, test_loader


def get_class_weights(train_df):
    counts = train_df["target"].value_counts().sort_index()
    weights = []
    total = len(train_df)

    for class_idx in range(CFG.NUM_CLASSES):
        count = counts.get(class_idx, 1)
        weights.append(total / (CFG.NUM_CLASSES * count))

    return torch.tensor(weights, dtype=torch.float32)


def get_criterion(loss_name, train_df):
    class_weights = get_class_weights(train_df).to(CFG.DEVICE)

    if loss_name == "ce":
        return torch.nn.CrossEntropyLoss(weight=class_weights)

    if loss_name == "focal":
        return FocalLossMultiClass(alpha=class_weights, gamma=2.0)

    raise ValueError("loss_name must be 'ce' or 'focal'")


def train_one_epoch(model, loader, optimizer, criterion, device, aug_mode="none"):
    model.train()
    running_loss = 0.0

    for images, targets, _ in tqdm(loader, leave=False):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        if aug_mode == "mixup":
            images, y_a, y_b, lam = mixup_data(images, targets, alpha=0.4)
            logits = model(images)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)

        elif aug_mode == "cutmix":
            images, y_a, y_b, lam = cutmix_data(images, targets, alpha=1.0)
            logits = model(images)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)

        else:
            logits = model(images)
            loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    y_true = []
    y_logits = []

    for images, targets, _ in tqdm(loader, leave=False):
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss = criterion(logits, targets)

        running_loss += loss.item() * images.size(0)

        y_true.extend(targets.cpu().numpy().tolist())
        y_logits.extend(logits.cpu().numpy().tolist())

    metrics, cm, y_prob, y_pred = compute_metrics_multiclass(y_true, y_logits)
    return running_loss / len(loader.dataset), metrics, cm, y_true, y_prob, y_pred


def plot_confusion_matrix(cm, save_path):
    class_names = CFG.CLASSES

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.yticks(range(len(class_names)), class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def run_training(model_name, fold, img_size, batch_size, loss_name, aug_mode, run_aug_label):
    set_seed(CFG.SEED)
    device = CFG.DEVICE

    df = pd.read_csv(CFG.METADATA_PATH)
    train_df = df[(df["split"] == "trainval") & (df["fold"] != fold)].copy()

    train_loader, val_loader, test_loader = get_loaders(df, fold, img_size, batch_size)

    model = get_model(model_name).to(device)
    criterion = get_criterion(loss_name, train_df)

    run_name = f"{model_name}__loss_{loss_name}__aug_{run_aug_label}"
    results_dir = CFG.MODELS_DIR / run_name / f"fold_{fold}"
    results_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_f1 = -1.0
    best_path = results_dir / "best_model.pt"

    # Phase 1: transfer learning
    freeze_backbone(model, model_name)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CFG.LR_HEAD,
        weight_decay=CFG.WEIGHT_DECAY
    )

    for epoch in range(CFG.FREEZE_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, aug_mode)
        val_loss, val_metrics, _, *_ = evaluate(model, val_loader, criterion, device)

        row = {
            "phase": "transfer_learning",
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics
        }
        history.append(row)
        print(row)

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            torch.save(model.state_dict(), best_path)

    # Phase 2: fine-tuning
    unfreeze_all(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CFG.LR_FINETUNE,
        weight_decay=CFG.WEIGHT_DECAY
    )

    for epoch in range(CFG.FINETUNE_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, aug_mode)
        val_loss, val_metrics, _, *_ = evaluate(model, val_loader, criterion, device)

        row = {
            "phase": "fine_tuning",
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics
        }
        history.append(row)
        print(row)

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            torch.save(model.state_dict(), best_path)

    # Final test
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_loss, test_metrics, test_cm, y_true, y_prob, y_pred = evaluate(model, test_loader, criterion, device)

    print("\nFinal Test Metrics:")
    print(test_metrics)

    pd.DataFrame(history).to_csv(results_dir / "training_history.csv", index=False)

    with open(results_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4)

    plot_confusion_matrix(test_cm, results_dir / "confusion_matrix.png")

    preds_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred
    })
    prob_cols = pd.DataFrame(y_prob, columns=[f"prob_{c}" for c in CFG.CLASSES])
    preds_df = pd.concat([preds_df, prob_cols], axis=1)
    preds_df.to_csv(results_dir / "test_predictions.csv", index=False)

    print(f"\nSaved results to: {results_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline_cnn",
                        choices=["baseline_cnn", "resnet18", "resnet50", "efficientnet_b0", "vit_b_16"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "focal"])
    parser.add_argument("--aug", type=str, default="traditional",
                        choices=["traditional", "mixup", "cutmix"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    actual_aug_mode = "none" if args.aug == "traditional" else args.aug

    run_training(
        model_name=args.model,
        fold=args.fold,
        img_size=args.img_size,
        batch_size=args.batch_size,
        loss_name=args.loss,
        aug_mode=actual_aug_mode,
        run_aug_label=args.aug
    )