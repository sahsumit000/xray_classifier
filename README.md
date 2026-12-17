# Medical X-Ray Image Classification

Classifies chest X-rays as NORMAL or PNEUMONIA using DenseNet121 transfer learning.

> Educational use only. This is not a medical device.

## Setup
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Dataset
Download "Chest X-Ray Images (Pneumonia)" by Paul Mooney from Kaggle and unzip it so you have:

    data/chest_xray/
      train/NORMAL  train/PNEUMONIA
      test/NORMAL   test/PNEUMONIA

The dataset's small `val` folder is not used; 15% of `train` is held out instead, split by patient ID taken from the filename.

## Run
    python train.py                      # saves the best model to model.pt
    python evaluate.py                   # report, ROC AUC, confusion matrix
    python predict.py path/to/xray.jpeg  # prediction and gradcam.png
    streamlit run app.py                 # web demo

A GPU is recommended (Google Colab works). The first training run downloads ImageNet weights.

## Files
- `common.py`: model and preprocessing
- `train.py`, `evaluate.py`, `predict.py`, `app.py`

## Limitations
The images are from children at a single hospital, so results may not carry over to adults or other scanners. Grad-CAM shows where the model looked, not proof that it is right.
# xray_classifier
