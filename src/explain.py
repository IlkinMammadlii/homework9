import argparse
import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CFG
from src.dataset import get_transforms
from src.models import get_model


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, inp, out):
        self.activations = out

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, x, class_idx):
        self.model.zero_grad()
        out = self.model(x)
        score = out[:, class_idx]
        score.backward(torch.ones_like(score))

        gradients = self.gradients[0].detach().cpu().numpy()
        activations = self.activations[0].detach().cpu().numpy()

        weights = gradients.mean(axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]))
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam


def overlay_cam(image_rgb, cam):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = 0.6 * image_rgb + 0.4 * heatmap
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--run_name", type=str, default="resnet18")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--num_images", type=int, default=8)
    args = parser.parse_args()

    device = CFG.DEVICE
    df = pd.read_csv(CFG.METADATA_PATH)
    test_df = df[df["split"] == "test"].head(args.num_images).copy()

    model = get_model(args.model).to(device)
    weights_path = CFG.MODELS_DIR / args.run_name / f"fold_{args.fold}" / "best_model.pt"

    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    if args.model in ["resnet18", "resnet50"]:
        target_layer = model.layer4[-1]
    elif args.model == "efficientnet_b0":
        target_layer = model.features[-1]
    else:
        raise ValueError("This explain.py version is prepared for ResNet/EfficientNet.")

    gradcam = GradCAM(model, target_layer)
    transform = get_transforms(img_size=CFG.IMG_SIZE, train=False)

    save_dir = CFG.PLOTS_DIR / "gradcam_examples" / args.run_name / f"fold_{args.fold}"
    save_dir.mkdir(parents=True, exist_ok=True)

    for i, row in test_df.iterrows():
        pil_img = Image.open(row["image_path"]).convert("RGB")
        image_np = np.array(pil_img.resize((CFG.IMG_SIZE, CFG.IMG_SIZE)))

        x = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_logits = model(x)
            pred_class = int(torch.argmax(pred_logits, dim=1).item())

        cam = gradcam.generate(x, pred_class)
        overlay = overlay_cam(image_np, cam)

        out_path = save_dir / f"gradcam_{i}_{CFG.IDX_TO_CLASS[pred_class]}.png"
        Image.fromarray(overlay).save(out_path)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main() 