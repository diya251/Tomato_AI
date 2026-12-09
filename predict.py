"""Backend entry point:  from predict import predict_image;  predict_image('leaf.jpg')"""
import json, torch
from PIL import Image
from train_classifier import build_model, eval_tf

_dev = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = json.load(open("classes.json"))
_model = build_model(len(CLASSES)); _model.load_state_dict(torch.load("best_model.pt", map_location=_dev)); _model.to(_dev).eval()
_tf = eval_tf()

def predict_pil(img, topk=3):
    x = _tf(img.convert("RGB")).unsqueeze(0).to(_dev)
    with torch.no_grad():
        p = torch.softmax(_model(x), 1)[0]
    c, i = p.topk(topk)
    return {"label": CLASSES[i[0]], "confidence": float(c[0]),
            "top_k": [{"label": CLASSES[j], "confidence": float(s)} for s, j in zip(c, i)]}

def predict_image(path, topk=3):
    return predict_pil(Image.open(path), topk)

if __name__ == "__main__":
    import sys; print(json.dumps(predict_image(sys.argv[1]), indent=2))
