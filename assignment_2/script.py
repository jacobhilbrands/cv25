import os
import json
import argparse
import torch
import torch.nn as nn
import cv2
from torchvision import models
from torchvision.models import ResNet50_Weights
from torchvision.transforms import v2 as transforms
from tqdm import tqdm


class RegressionHead(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
        )
    def forward(self, x):
        return self.net(x)


class ClassificationHead(nn.Module):
    def __init__(self, in_features, hidden=256, p_drop=0.5, num_classes=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(hidden, num_classes),
        )
    def forward(self, x):
        return self.net(x)


def get_transform():
    return transforms.Compose([
        transforms.ToImage(),
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])


def make_regression():
    m = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    m.fc = RegressionHead(m.fc.in_features)
    return m


def make_classification():
    m = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    m.fc = ClassificationHead(m.fc.in_features)
    return m


MODEL_VARIANTS = {
    "reg_freeze":   (make_regression,     "resnet50_chesscount_best_regression_freeze.pth",    "regression"),
    "reg_nofreeze": (make_regression,     "resnet50_chesscount_best_regression_no_freeze.pth", "regression"),
    "clf_freeze":   (make_classification, "resnet50_chesscount_best_classification_freeze.pth",    "classification"),
    "clf_nofreeze": (make_classification, "resnet50_chesscount_best_classification_no_freeze.pth", "classification"),
}

DEFAULT_VARIANT = "reg_nofreeze"


def load_model(variant_name, device):
    if variant_name not in MODEL_VARIANTS:
        raise ValueError(f"Unknown variant `{variant_name}`; choose from {list(MODEL_VARIANTS)}")
    factory, ckpt_name, task = MODEL_VARIANTS[variant_name]
    model = factory().to(device).eval()
    script_dir = os.path.dirname(os.path.realpath(__file__))
    ckpt_path = os.path.join(script_dir, ckpt_name)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    return model, task


def run_inference(variant, input_json, output_json, device):
    model, task = load_model(variant, device)
    transform = get_transform()
    with open(input_json, "r") as f:
        image_files = json.load(f)["image_files"]

    results = []
    for path in tqdm(image_files, desc="Predicting"):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Could not load {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = transform(img).to(device).unsqueeze(0)
        with torch.no_grad():
            out = model(x)

        if task == "regression":
            pred = out.squeeze().item()
            count = int(round(pred))
            count = max(1, min(32, count))
        else:
            logits = out.cpu().numpy().reshape(-1, 32)
            cls    = logits.argmax(axis=1)[0] + 1
            count  = int(cls)

        results.append({"image": path, "num_pieces": count})

    with open(output_json, "w") as f:
        json.dump(results, f, indent=4)
    print(f"[INFO] Wrote {len(results)} entries to {output_json}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", "-m", choices=MODEL_VARIANTS.keys(),
                   default=DEFAULT_VARIANT,
                   help="Which trained variant to use")
    p.add_argument("--input", "-i", default="input.json",
                   help="Path to input.json")
    p.add_argument("--output", "-o", default="output.json",
                   help="Path to write output.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Running variant: {args.model}")
    run_inference(args.model, args.input, args.output, device)


if __name__ == "__main__":
    main()