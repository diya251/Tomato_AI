"""Fine-tune EfficientNet-B0. Usage: python train_classifier.py --data data --epochs 8"""
import argparse, json, torch, torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
def train_tf(): return transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)), transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(), transforms.RandomRotation(30),
    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1), transforms.RandomGrayscale(0.05),
    transforms.GaussianBlur(3, (0.1, 1.5)), transforms.ToTensor(),
    transforms.Normalize(MEAN, STD), transforms.RandomErasing(0.25)])
def eval_tf(): return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

def build_model(n):
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = datasets.ImageFolder(f"{a.data}/train", train_tf())
    va = datasets.ImageFolder(f"{a.data}/val", eval_tf())
    tl = DataLoader(tr, a.bs, shuffle=True, num_workers=2, pin_memory=True)
    vl = DataLoader(va, a.bs, num_workers=2)
    json.dump(tr.classes, open("classes.json", "w"))
    model = build_model(len(tr.classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    best = 0
    for ep in range(a.epochs):
        model.train()
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        model.eval(); ok = n = 0
        with torch.no_grad():
            for x, y in vl:
                p = model(x.to(dev)).argmax(1).cpu(); ok += (p == y).sum().item(); n += len(y)
        acc = ok / n; print(f"epoch {ep+1}/{a.epochs}  val_acc={acc:.4f}")
        if acc > best:
            best = acc; torch.save(model.state_dict(), "best_model.pt")
    print("best val acc:", best)
