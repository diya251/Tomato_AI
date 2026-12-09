"""Grad-CAM + SHAP.  Usage: python explain.py leaf.jpg --data data  -> explain_<name>.png"""
import argparse, json, glob, numpy as np, torch, cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from train_classifier import build_model, eval_tf, MEAN, STD

dev = "cuda" if torch.cuda.is_available() else "cpu"
classes = json.load(open("classes.json"))
model = build_model(len(classes)); model.load_state_dict(torch.load("best_model.pt", map_location=dev)); model.to(dev).eval()
tf = eval_tf()

def gradcam(x, cls=None):
    feats, grads = {}, {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: feats.update(a=o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.update(a=go[0]))
    out = model(x); cls = int(out.argmax(1)) if cls is None else cls
    model.zero_grad(); out[0, cls].backward(); h1.remove(); h2.remove()
    w = grads["a"].mean((2, 3), keepdim=True)
    cam = torch.relu((w * feats["a"]).sum(1))[0].detach().cpu().numpy()
    cam = cv2.resize(cam, (224, 224)); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, cls, torch.softmax(out, 1)[0, cls].item()

def shap_map(x, bg):
    import shap
    ex = shap.GradientExplainer(model, bg)
    vals, idx = ex.shap_values(x, ranked_outputs=1)
    v = vals[0] if isinstance(vals, list) else vals
    v = np.asarray(v)
    if v.ndim == 5: v = v[..., 0]          # newer shap: trailing output axis
    v = v[0].transpose(1, 2, 0)            # H,W,3
    return v.sum(-1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--data", default="data")
    ap.add_argument("--no-shap", action="store_true"); a = ap.parse_args()
    img = Image.open(a.image).convert("RGB").resize((224, 224)); x = tf(img).unsqueeze(0).to(dev)
    cam, cls, conf = gradcam(x.clone().requires_grad_(True))
    rgb = np.array(img); heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = (0.55 * rgb + 0.45 * heat).astype(np.uint8)
    panels = [("Input", rgb), ("Grad-CAM", overlay)]
    if not a.no_shap:
        files = glob.glob(f"{a.data}/train/*/*")[:2000]
        bg = torch.stack([tf(Image.open(f).convert("RGB")) for f in np.random.choice(files, 20, replace=False)]).to(dev)
        s = shap_map(x, bg); lim = np.abs(s).max() + 1e-8
        panels.append(("SHAP", (s, lim)))
    fig, ax = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
    for k, (t, d) in zip(ax, panels):
        if t == "SHAP": k.imshow(rgb, alpha=.4); k.imshow(d[0], cmap="seismic", vmin=-d[1], vmax=d[1], alpha=.7)
        else: k.imshow(d)
        k.set_title(t); k.axis("off")
    fig.suptitle(f"{classes[cls]}  ({conf:.1%})"); plt.tight_layout()
    out = f"explain_{a.image.split('/')[-1].rsplit('.',1)[0]}.png"; plt.savefig(out, dpi=150); print("saved", out)
