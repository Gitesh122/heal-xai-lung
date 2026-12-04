# Explainable AI for Automated Prediction of Lung Diseases from Chest X-Ray (HEAL-XAI)

## Setup (Python 3.10 - 3.12)
    pip install -r requirements.txt

## Run
    streamlit run app.py

In the app (first tab) upload your dataset as a .zip, or type a folder path, then press
"Load and check dataset" and "Start training". Everything else (Predict, Model performance) is in the other tabs.

## Accepted dataset layouts
    A) dataset/train/<class>/*.jpg  + dataset/val/<class>/ + dataset/test/<class>/   (val/valid/validation, test/testing also work)
    B) dataset/<class>/*.jpg   -> split automatically 70/15/15
Missing val/test folders are carved out of train. A single wrapper folder inside the zip is fine.
Formats: jpg, jpeg, png, bmp. Corrupt files are skipped automatically.

## Command line (optional)
    python train.py --data mydataset.zip --mode both --head-epochs 5 --ft-epochs 15

## Files -> project objectives
1. Dataset input: `app.py`, `data_utils.py`
2. Cleaning + augmentation: `data_utils.py`
3. Model: `model.py` (EfficientNetB0, 2-phase transfer learning)
4. Evaluation (recall focus): `trainer.py` -> `reports/`
5. HEAL-XAI: `heal_xai.py`
6. Grad-CAM: `gradcam.py`
7. Streamlit app: `app.py`

Notes: first run downloads ImageNet weights (internet needed once). A GPU is strongly recommended for real datasets.
