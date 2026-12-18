# Dataset

This directory stores the CSV datasets used for training and evaluating the hand gesture recognition model.

## Dataset Format

Each sample contains:

- 63 numerical features extracted from 21 hand landmarks.
- One label representing the recognised gesture.

The labels are:

| Label | Gesture |
|---|---|
| 0 | Closed fist |
| 1 | One finger |
| 2 | Two fingers |
| 3 | Three fingers |
| 4 | Four fingers |
| 5 | Open palm |

## Dataset Collection

The dataset was collected using a webcam and MediaPipe Hand Landmarker.

To collect your own samples, run the data collection script from the project root:

```bash
python src/collect_data.py
```

Follow the on-screen instructions to select a gesture and capture samples.

If you are collecting data for both hands, ensure the collector applies the same handedness-aware mirror normalisation used during model training and prediction.

## Dataset Files

The following files are generated locally:

- `gestures.csv` – original left-hand samples.
- `right_hand_gestures.csv` – right-hand samples.
- `combined_gestures.csv` – combined and shuffled dataset.

These files are excluded from GitHub because they are generated training data and are not required to run the supplied trained model.

To train a new classifier, collect the required samples and follow the instructions in the root README.