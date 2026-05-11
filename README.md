# Real-time ASL Hand Sign Recognition — CNN

A PyTorch CNN that classifies the 26 ASL alphabet letters and runs live inference via webcam using OpenCV.

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Dataset

**Kaggle:** [ASL Alphabet by Grassknoted](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)  
87,000 images across 29 classes. We use only the 26 letter classes (A–Z).

### Download via Kaggle CLI

```bash
# 1. Put your kaggle.json API token in ~/.kaggle/kaggle.json
kaggle datasets download -d grassknoted/asl-alphabet -p data/raw --unzip
```

### Prepare the data (train/val/test split)

```bash
python -m src.dataset
```

---

## Training

```bash
python -m src.train
```

Checkpoints are saved to `checkpoints/` after every epoch.  
Best model (by val accuracy) → `checkpoints/best_model.pth`.  
Loss and accuracy curves are saved to the project root.

---

## Evaluation

```bash
python -m src.evaluate
# or with a specific checkpoint:
python -m src.evaluate --checkpoint checkpoints/epoch_10.pth
```

Prints classification report and saves `confusion_matrix.png`.

---

## Live Webcam Inference

```bash
python -m src.predict
```

Hold your hand inside the green ROI box. Press **q** to quit.

---

## Project Structure

```
sign-language-cnn/
├── config.py           ← all hyperparameters and paths
├── src/
│   ├── model.py        ← CNN architecture
│   ├── dataset.py      ← SignDataset + data preparation
│   ├── train.py        ← training loop
│   ├── evaluate.py     ← test-set evaluation + confusion matrix
│   ├── predict.py      ← live webcam inference
│   └── utils.py        ← plotting helpers
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_prototyping.ipynb
├── data/               (gitignored)
└── checkpoints/        (gitignored)
```

---

## Hyperparameters

All in `config.py`:

| Parameter | Default |
|---|---|
| `IMG_SIZE` | 64 |
| `BATCH_SIZE` | 64 |
| `NUM_EPOCHS` | 20 |
| `LEARNING_RATE` | 1e-3 |
| `WEIGHT_DECAY` | 1e-4 |
| `FLIP_PROB` | 0.5 |
| `ROTATION_DEGREES` | 15 |

---

## Model Architecture

3-block CNN: `Conv2d → BatchNorm → ReLU → MaxPool → Dropout` × 3  
Classifier: `Flatten → Linear(512) → ReLU → Dropout → Linear(26)`  
Loss: `CrossEntropyLoss`  
Optimizer: `Adam` with `StepLR` scheduler
