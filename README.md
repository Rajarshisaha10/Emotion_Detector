# Emotion Detector

A CNN-based facial emotion classifier trained on the FER-2013 dataset, served through a simple Streamlit web app. Upload a grayscale face image (or point to a file path) and the model predicts one of 7 emotions with a confidence score.

> **Note:** This is a static single-image classifier, not a real-time/video pipeline. You upload one image at a time; there is no webcam or live video support.

## Demo

The app lets you either upload an image file or type a local file path, then click "Predict Emotion" to see the predicted label, emoji, confidence percentage, and a bar chart of confidence scores across all 7 classes.

## Model Architecture

A 4-block Sequential CNN built in `main.py`:

| Block | Filters | Kernel | Extras |
|-------|---------|--------|--------|
| 1 | 64  | 3x3 | BatchNorm, MaxPool, Dropout(0.25) |
| 2 | 128 | 5x5 | BatchNorm, MaxPool, Dropout(0.25) |
| 3 | 256 | 3x3 | BatchNorm, MaxPool, Dropout(0.25) |
| 4 | 512 | 3x3 | BatchNorm, MaxPool, Dropout(0.25) |

Followed by a Flatten → Dense(128) → Dense(256) → Dense(7, softmax) head.

- Input: 48x48 grayscale images
- Output: 7 emotion classes — Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
- Optimizer: Adam, Loss: categorical crossentropy
- Callbacks: `EarlyStopping` (patience=5, restores best weights) and `ReduceLROnPlateau` (factor=0.5, patience=3)
- Trained for up to 50 epochs (subject to early stopping)

**Note on preprocessing:** images are only rescaled (`1./255`); no data augmentation (flip/rotation/zoom) is applied in the current `ImageDataGenerator` setup.

## Dataset

Expects the [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) dataset organized as:

```
Facial_images/
├── training/
│   ├── Angry/
│   ├── Disgust/
│   ├── Fear/
│   ├── Happy/
│   ├── Neutral/
│   ├── Sad/
│   └── Surprise/
└── validation/
    ├── Angry/
    ├── ...
```

This folder is not included in the repo — download FER-2013 separately and arrange it in this structure before training.

## Project Structure

```
.
├── main.py              # Model definition, training, saves face_emotion_classification.keras
├── app.py                # Streamlit inference app
└── requirements.txt      # Python dependencies
```

## Setup

```bash
git clone https://github.com/Rajarshisaha10/Emotion_Detector.git
cd Emotion_Detector
pip install -r requirements.txt
```

## Training

1. Download FER-2013 and arrange it as shown in [Dataset](#dataset).
2. Run:

```bash
python main.py
```

This trains the model, saves it as `face_emotion_classification.keras`, and writes a training curve plot to `training_history.png`.

## Running the App

Make sure `face_emotion_classification.keras` exists in the project root (from training, or your own trained file), then:

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, upload a face image (or enter a file path), and click **Predict Emotion**.

## Requirements

See `requirements.txt`. Core dependencies: TensorFlow/Keras, Streamlit, OpenCV, NumPy, Matplotlib.

## Known Limitations

- Single static image input only — no real-time video/webcam inference.
- No data augmentation currently applied during training.
- No pretrained/checkpoint model is committed to the repo — you must train it yourself before running the app.
- No reported accuracy/F1 metrics on the validation set are included in this repo; run training yourself and log results if you want to cite a number.

## License

Not specified.
