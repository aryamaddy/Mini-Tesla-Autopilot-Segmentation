"""Train U-Net (ResNet34) on the comma10k road semantic segmentation dataset."""

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from autopilot_utils import (
    CLASS_NAMES,
    IMG_SIZE,
    NUM_CLASSES,
    build_model,
    preprocess_frame,
    rgb_to_mask,
)


class Comma10kDataset(Dataset):
    """PyTorch Dataset for comma10k RGB images and segmentation masks."""

    def __init__(self, img_files, img_dir, mask_dir, img_size=IMG_SIZE):
        self.img_files = img_files
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        filename = self.img_files[idx]
        img_bgr = cv2.imread(os.path.join(self.img_dir, filename))
        mask_bgr = cv2.imread(os.path.join(self.mask_dir, filename))
        if img_bgr is None or mask_bgr is None:
            raise FileNotFoundError(f"Missing image or mask for sample: {filename}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)

        # INTER_NEAREST preserves discrete RGB class labels when resizing masks
        mask_rgb = cv2.resize(mask_rgb, self.img_size, interpolation=cv2.INTER_NEAREST)
        img_tensor = preprocess_frame(img_rgb, self.img_size)
        mask = rgb_to_mask(mask_rgb)

        return img_tensor, torch.from_numpy(mask)


def compute_iou(preds, targets, num_classes=NUM_CLASSES):
    """Compute per-class Intersection over Union for a batch of predictions."""
    ious = []
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)
    for cls in range(num_classes):
        pred_inds = preds_flat == cls
        target_inds = targets_flat == cls
        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()
        ious.append(float("nan") if union == 0 else intersection / union)
    return ious


def evaluate(model, val_loader, criterion, device):
    """Run validation and return average loss, per-class IoUs, and mIoU."""
    model.eval()
    val_loss = 0.0
    class_ious = [[] for _ in range(NUM_CLASSES)]

    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            val_loss += criterion(logits, masks).item()

            preds = torch.argmax(logits, dim=1)
            batch_ious = compute_iou(preds, masks)
            for cls_idx in range(NUM_CLASSES):
                if not np.isnan(batch_ious[cls_idx]):
                    class_ious[cls_idx].append(batch_ious[cls_idx])

    val_loss /= len(val_loader)
    mean_class_ious = [float(np.mean(scores)) if scores else 0.0 for scores in class_ious]
    miou = float(np.mean(mean_class_ious))
    return val_loss, mean_class_ious, miou


def train(args):
    """Train the model on comma10k and save the best checkpoint by validation mIoU."""
    img_dir = os.path.join(args.data_dir, "imgs")
    mask_dir = os.path.join(args.data_dir, "masks")
    if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
        raise FileNotFoundError(
            f"Expected 'imgs/' and 'masks/' inside '{args.data_dir}'. "
            "Clone commaai/comma10k first."
        )

    img_files = sorted(os.listdir(img_dir))
    if args.subset_size > 0:
        img_files = img_files[: args.subset_size]

    train_files, val_files = train_test_split(img_files, test_size=0.2, random_state=42)
    train_dataset = Comma10kDataset(train_files, img_dir, mask_dir)
    val_dataset = Comma10kDataset(val_files, img_dir, mask_dir)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    model = build_model(encoder_name="resnet34", encoder_weights="imagenet").to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_miou = 0.0
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for imgs, masks in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]", leave=False
        ):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss, class_ious, miou = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val mIoU: {miou:.4f}"
        )
        per_class = " | ".join(
            f"{CLASS_NAMES[i]}: {class_ious[i]:.3f}" for i in range(NUM_CLASSES)
        )
        print(f"  Per-class IoU -> {per_class}")

        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), args.output)
            print(f"  --> Saved new best model to {args.output} (mIoU: {best_miou:.4f})")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Mini Tesla Autopilot road segmentation")
    parser.add_argument("--data-dir", default="comma10k", help="Path to comma10k dataset root")
    parser.add_argument(
        "--subset-size", type=int, default=2000, help="Number of images to use (0 for all)"
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count")
    parser.add_argument(
        "--output", default="best_autopilot_model.pth", help="Output checkpoint path"
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
