import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor


class CropHealthPerception(nn.Module):
    """Small perception model: frozen CLIP ViT-B-32 vision backbone + a trainable head.

    Maps an image to a health/stress classification. The output logits can be mapped
    to a stress signal (e.g., P(healthy) vs disease classes) that feeds the world model.
    """

    def __init__(self, n_classes, backbone="openai/clip-vit-base-patch32", freeze_backbone=True,
                 hidden=256):
        super().__init__()
        self.n_classes = n_classes
        self.backbone = CLIPModel.from_pretrained(backbone).vision_model
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(
            nn.Linear(self.backbone.config.hidden_size, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, pixel_values):
        feats = self.backbone(pixel_values=pixel_values).pooler_output  # [B, 768]
        return self.head(feats)


def get_processor():
    return CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


def raw_collate(batch):
    """Return the raw batch of dicts (images stay as PIL); the processor converts them."""
    return {
        "image": [b["image"] for b in batch],
        "label": [b["label"] for b in batch],
    }


def train_epoch(model, processor, loader, optimizer, criterion, device):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        images = batch["image"]
        labels = batch["label"]
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        labels = torch.tensor(labels).to(device)
        optimizer.zero_grad()
        logits = model(pixel_values)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
        n += len(labels)
    return total / max(1, n)


@torch.no_grad()
def evaluate(model, processor, loader, device):
    model.eval()
    correct, n = 0, 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for batch in loader:
        inputs = processor(images=batch["image"], return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        labels = torch.tensor(batch["label"]).to(device)
        logits = model(pixel_values)
        loss = criterion(logits, labels)
        total_loss += loss.item() * len(labels)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        n += len(labels)
    return total_loss / max(1, n), correct / max(1, n)