# Models

This directory contains the trained machine learning classifier and the MediaPipe hand landmark detection model.

## Files

### `gesture_model.pkl`

The trained Random Forest classifier used to recognise hand gestures from extracted landmark features.

The model expects:

- 63 numerical input features.
- 21 hand landmarks.
- Three coordinates per landmark (x, y and z).
- Handedness-aware mirror normalisation applied before prediction.

The model was trained to classify six gestures, labelled 0–5.

### `hand_landmarker.task`

The MediaPipe Hand Landmarker model asset used to detect and locate hand landmarks in webcam frames.

This is separate from the Random Forest classifier.

## Usage

The real-time prediction script loads the trained classifier and MediaPipe model automatically from this directory.

Run the application from the project root:

```bash
python src/predict.py
```

## Compatibility

The Joblib classifier should be loaded using compatible versions of Python, Scikit-learn and its dependencies.

Only load trusted `.pkl` files because deserialising untrusted pickle-based files can execute malicious code.