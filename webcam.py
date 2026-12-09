"""Near-real-time webcam classification with temporal smoothing. Press q to quit."""
import cv2, collections, numpy as np, torch
from PIL import Image
from predict import _model, _tf, _dev, CLASSES

N = 8; buf = collections.deque(maxlen=N)
cap = cv2.VideoCapture(0); k = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    k += 1
    if k % 3 == 0:                       # classify every 3rd frame
        x = _tf(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(_dev)
        with torch.no_grad(): buf.append(torch.softmax(_model(x), 1)[0].cpu().numpy())
    if buf:
        p = np.mean(buf, 0); i = int(p.argmax())
        cv2.putText(frame, f"{CLASSES[i]} {p[i]:.0%}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2)
    cv2.imshow("Tomato disease", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break
cap.release(); cv2.destroyAllWindows()
