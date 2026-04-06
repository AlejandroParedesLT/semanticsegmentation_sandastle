import os
import argparse
from glob import glob
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models.segmentation as segmentation


# ----------------------------
# 1. DATASET
# ----------------------------
class SegDataset(Dataset):
    def __init__(self, images, masks, transform=None):
        self.images = images
        self.masks = masks
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        mask = Image.open(self.masks[idx])

        img = np.array(img)
        mask = np.array(mask).astype(np.int64)  # class labels

        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented["image"], augmented["mask"]

        img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
        mask = torch.tensor(mask).long()

        return img, mask


# ----------------------------
# 2. SIMPLE AUGMENTATIONS
# (You can later upgrade to Albumentations)
# ----------------------------
def get_transforms(img_size=512):
    from torchvision.transforms import functional as F

    class SimpleTransform:
        def __call__(self, sample):
            img, mask = sample["image"], sample["mask"]
            img = Image.fromarray(img)
            mask = Image.fromarray(mask)

            # Resize
            img = img.resize((img_size, img_size))
            mask = mask.resize((img_size, img_size), Image.NEAREST)

            img = np.array(img)
            mask = np.array(mask)

            return {"image": img, "mask": mask}

    return SimpleTransform()


# ----------------------------
# 3. MODEL LOADER
# ----------------------------
def load_model(num_classes):
    model = segmentation.deeplabv3_resnet50(
        weights=segmentation.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1,
        progress=True
    )

    # Replace classifier for your classes
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)

    return model


# ----------------------------
# 4. TRAINING LOOP
# ----------------------------
def train(model, train_loader, val_loader, device, epochs, lr):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)["out"]

            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)["out"]
                loss = criterion(outputs, masks)
                val_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_deeplabv3plus.pth")
            print("✔ Model saved")

    print("Training complete.")


# ----------------------------
# 5. MAIN ENTRY POINT
# ----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, required=True,
                        help="Must contain images/ and masks/")
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=512)

    args = parser.parse_args()

    root = args.data_root
    img_paths = sorted(glob(os.path.join(root, "images", "train", "*.*")))
    mask_paths = sorted(glob(os.path.join(root, "masks", "train", "*.*")))

    # Build dictionary of masks by filename (without extension)
    mask_dict = {os.path.splitext(os.path.basename(m))[0]: m for m in mask_paths}

    # Keep only images that have a corresponding mask
    paired_imgs, paired_masks = [], []
    for img in img_paths:
        key = os.path.splitext(os.path.basename(img))[0]
        if key in mask_dict:
            paired_imgs.append(img)
            paired_masks.append(mask_dict[key])
        else:
            print(f"Warning: no mask found for image {img}")

    # Split 85/15
    n = len(img_paths)
    split = int(n * 0.95)

    train_imgs, val_imgs = paired_imgs[:split], paired_imgs[split:]
    train_masks, val_masks = paired_imgs[:split], paired_imgs[split:]

    transform = get_transforms(args.img_size)

    train_ds = SegDataset(train_imgs, train_masks, transform)
    val_ds = SegDataset(val_imgs, val_masks, transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(args.num_classes).to(device)

    train(model, train_loader, val_loader, device,
          epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()


# Link:
# 