import argparse
import torch
from PIL import Image
from torchvision import transforms

from src.config import CFG
from src.models import get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()

    device = CFG.DEVICE

    model = get_model(args.model).to(device)
    weights_path = CFG.MODELS_DIR / args.model / f"fold_{args.fold}" / "best_model.pt"
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((CFG.IMG_SIZE, CFG.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(args.image).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_class = CFG.IDX_TO_CLASS[pred_idx]

    print(f"Predicted class: {pred_class}")
    print("Class probabilities:")
    for i, p in enumerate(probs):
        print(f"{CFG.IDX_TO_CLASS[i]}: {p:.4f}")


if __name__ == "__main__":
    main()