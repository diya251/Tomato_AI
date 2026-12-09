# Tomato Disease & Pest AI — starter pipeline

## Run on Google Colab (GPU runtime)
```bash
!pip install -q -r requirements.txt kaggle
# Upload kaggle.json, then download PlantVillage (check the dataset slug on Kaggle if this one changes):
!kaggle datasets download -d abdallahalidev/plantvillage-dataset && unzip -q plantvillage-dataset.zip
!python prepare_data.py --src plantvillage\ dataset/color --dst data
!python train_classifier.py --data data --epochs 8
!python evaluate.py --data data
!python explain.py data/test/<class_folder>/<any_image>.jpg --data data
```
Outputs: best_model.pt, classes.json, report.txt, confusion_matrix.png, explain_*.png

## Backend integration
`from predict import predict_image` -> {"label", "confidence", "top_k"}.
Grad-CAM: `explain.gradcam`. SHAP is slow; run on demand only.

## Field images
Add folders `Tomato___<class>` with real photos to the source dir before prepare_data.py,
or fine-tune further on them. Report accuracy on field images separately from PlantVillage.

## Detection (needs annotation)
Annotate in Roboflow/CVAT (one box per pest or lesion), export YOLOv8 format into detection/dataset,
edit detection/data.yaml names, then `python detection/train_yolo.py`. Run with `detection/detect.py`.

## Webcam
`python webcam.py` (local machine, not Colab). Uses 8-frame smoothing instead of an LSTM.
