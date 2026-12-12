import argparse, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from training.model import AgeResNet18

class UTKFaceDataset(Dataset):
    def __init__(self, root):
        self.items = []
        for path in Path(root).rglob("*"):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                age = int(path.name.split("_", 1)[0])
                if 0 <= age <= 116:
                    self.items.append((path, age))
            except (ValueError, IndexError):
                continue
        if not self.items:
            raise RuntimeError("No UTKFace-style files found. Expected filenames like 25_0_2_....jpg")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=.12, contrast=.12),
            transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406], [.229,.224,.225])
        ])

    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        path, age = self.items[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), torch.tensor(float(age), dtype=torch.float32)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    dataset = UTKFaceDataset(args.data_dir)
    val_size = max(1, int(.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(42))
    # Validation should not use random augmentation.
    val_ds.dataset.transform = transforms.Compose([
        transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406], [.229,.224,.225])
    ])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AgeResNet18(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()
    best_mae = float("inf")
    Path("models").mkdir(exist_ok=True)
    for epoch in range(args.epochs):
        model.train(); train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward(); optimizer.step()
            train_loss += loss.item() * len(y)
        model.eval(); errors = []
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device)).clamp(0, 116).cpu()
                errors.extend(torch.abs(pred-y).tolist())
        mae = float(np.mean(errors))
        print(f"Epoch {epoch+1}/{args.epochs} | train_MAE_loss={train_loss/train_size:.2f} | val_MAE={mae:.2f}")
        if mae < best_mae:
            best_mae = mae
            torch.save(model.cpu().state_dict(), "models/custom_age_resnet18.pt")
            model.to(device)
    print(f"Best validation MAE: {best_mae:.2f} years")
    print("Checkpoint saved to models/custom_age_resnet18.pt")

if __name__ == "__main__":
    main()
