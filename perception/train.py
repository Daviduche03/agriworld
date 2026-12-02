import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perception.model import CropHealthPerception, get_processor

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


@torch.no_grad()
def extract_features(model, processor, ds, device, batch_size=24):
    feats = []
    labels = []
    for i in range(0, len(ds), batch_size):
        chunk = ds[i:i + batch_size]
        images = list(chunk["image"])
        inputs = processor(images=images, return_tensors="pt")
        out = model.backbone(pixel_values=inputs["pixel_values"].to(device)).pooler_output
        feats.append(out.cpu().numpy())
        labels.append(np.asarray(chunk["label"]))
    return np.concatenate(feats), np.concatenate(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aquib1011/maize-leaf-disease")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="crop_health_perception.pt")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    cache_dir = os.path.join(RESULTS_DIR, "maize_feats")
    os.makedirs(cache_dir, exist_ok=True)
    feat_cache = os.path.join(cache_dir, "features.npz")

    if os.path.exists(feat_cache):
        print("loading cached features")
        d = np.load(feat_cache)
        tr_feat, tr_lab, va_feat, va_lab = d["tr_feat"], d["tr_lab"], d["va_feat"], d["va_lab"]
    else:
        ds = load_dataset(args.dataset)
        train_ds, val_ds = ds["train"], ds["test"]
        n_classes = train_ds.features["label"].num_classes
        print(f"train {len(train_ds)}, val {len(val_ds)}, classes {n_classes}")

        # temporary model just for feature extraction (frozen backbone)
        model = CropHealthPerception(n_classes, hidden=args.hidden).to(device)
        processor = get_processor()
        model.backbone.eval()

        print("extracting train features...", flush=True)
        tr_feat, tr_lab = extract_features(model, processor, train_ds, device)
        print("extracting val features...", flush=True)
        va_feat, va_lab = extract_features(model, processor, val_ds, device)
        np.savez_compressed(feat_cache, tr_feat=tr_feat, tr_lab=tr_lab, va_feat=va_feat, va_lab=va_lab)

    n_classes = int(tr_lab.max()) + 1
    print(f"train feats {tr_feat.shape}, val feats {va_feat.shape}, classes {n_classes}")

    # train only the head
    head = nn.Sequential(
        nn.Linear(tr_feat.shape[1], args.hidden),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(args.hidden, n_classes),
    ).to(device)

    train_ds_t = TensorDataset(torch.tensor(tr_feat), torch.tensor(tr_lab, dtype=torch.long))
    val_ds_t = TensorDataset(torch.tensor(va_feat), torch.tensor(va_lab, dtype=torch.long))
    train_loader = DataLoader(train_ds_t, batch_size=args.bs, shuffle=True)
    val_loader = DataLoader(val_ds_t, batch_size=args.bs, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(args.epochs):
        head.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
            n += len(yb)
        scheduler.step()

        head.eval()
        correct, nv, vloss = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = head(xb)
                vloss += criterion(logits, yb).item() * len(yb)
                correct += (logits.argmax(1) == yb).sum().item()
                nv += len(yb)
        va_acc = correct / max(1, nv)
        va_loss = vloss / max(1, nv)
        print(f"epoch {epoch+1:3d}/{args.epochs}  train {total/max(1,n):.4f}  val_acc {va_acc:.4f}  val_loss {va_loss:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"state_dict": head.state_dict(), "n_classes": n_classes, "hidden": args.hidden},
                       os.path.join(RESULTS_DIR, args.out))
    print(f"best val accuracy: {best_acc:.4f}")
    print(f"saved: {os.path.join(RESULTS_DIR, args.out)}")


if __name__ == "__main__":
    main()