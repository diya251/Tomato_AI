"""Usage: python evaluate.py --data data  -> report.txt, confusion_matrix.png"""
import argparse, json, torch, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from torchvision import datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from train_classifier import build_model, eval_tf

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
classes = json.load(open("classes.json"))
ds = datasets.ImageFolder(f"{a.data}/test", eval_tf())
model = build_model(len(classes)); model.load_state_dict(torch.load("best_model.pt", map_location=dev)); model.to(dev).eval()
yt, yp = [], []
with torch.no_grad():
    for x, y in DataLoader(ds, 64, num_workers=2):
        yp += model(x.to(dev)).argmax(1).cpu().tolist(); yt += y.tolist()
rep = classification_report(yt, yp, target_names=ds.classes, digits=4)
print(rep); open("report.txt", "w").write(rep)
cm = confusion_matrix(yt, yp)
plt.figure(figsize=(10, 8)); sns.heatmap(cm, annot=True, fmt="d", xticklabels=ds.classes, yticklabels=ds.classes, cmap="Greens")
plt.xticks(rotation=60, ha="right"); plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
