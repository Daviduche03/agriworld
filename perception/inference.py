import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perception.model import CropHealthPerception, get_processor

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Health classes -> a 0..1 stress signal (0 = healthy, 1 = fully stressed).
# Assumption: disease presence is a proxy for crop stress in the perception layer.
CLASS_NAMES = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]
STRESS_BY_CLASS = {"Blight": 0.9, "Common_Rust": 0.7, "Gray_Leaf_Spot": 0.8, "Healthy": 0.0}


class PerceptionModel:
    """Loads the trained perception head + frozen CLIP backbone, and maps an image
    to a structured observation: predicted class, confidence, and a stress signal."""

    def __init__(self, ckpt_path, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.n_classes = ckpt["n_classes"]

        # build full model to get the frozen backbone, then swap in the trained head
        full = CropHealthPerception(self.n_classes, hidden=ckpt["hidden"])
        self.backbone = full.backbone.to(self.device).eval()
        self.head = torch.nn.Sequential(
            torch.nn.Linear(self.backbone.config.hidden_size, ckpt["hidden"]),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(ckpt["hidden"], self.n_classes),
        )
        self.head.load_state_dict(ckpt["state_dict"])
        self.head.to(self.device).eval()
        self.processor = get_processor()

    @torch.no_grad()
    def observe(self, images):
        """images: PIL image or list of PIL images. Returns list of dicts with
        {class_name, confidence, stress}."""
        if not isinstance(images, (list, tuple)):
            images = [images]
        inputs = self.processor(images=images, return_tensors="pt")
        feats = self.backbone(pixel_values=inputs["pixel_values"].to(self.device)).pooler_output
        logits = self.head(feats)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        out = []
        for p in probs:
            idx = int(np.argmax(p))
            name = CLASS_NAMES[idx]
            out.append({
                "class": name,
                "confidence": float(p[idx]),
                "stress": float(STRESS_BY_CLASS.get(name, 0.0)),
                "probs": {CLASS_NAMES[i]: float(p[i]) for i in range(len(CLASS_NAMES))},
            })
        return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="crop_health_perception.pt")
    ap.add_argument("--image", required=True)
    args = ap.parse_args()

    from PIL import Image
    model = PerceptionModel(os.path.join(RESULTS_DIR, args.ckpt))
    img = Image.open(args.image).convert("RGB")
    print(model.observe(img))