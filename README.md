# Hand Gesture Recognition (0–5)

A real-time hand gesture recognition system built using Python, OpenCV, MediaPipe and Scikit-learn.

The project detects a hand through a webcam, extracts its 3D landmarks, processes the landmark coordinates and uses a trained Random Forest classifier to recognise hand gestures representing numbers from 0 to 5.

## Features

- Real-time hand detection using MediaPipe.
- Webcam video processing using OpenCV.
- Extraction of 21 hand landmarks.
- Wrist-relative feature extraction.
- Scale normalisation.
- Handedness-aware mirror normalisation for left and right hands.
- Random Forest classification.
- Real-time prediction with confidence display.
- Majority-vote prediction smoothing.
- Confidence threshold to display uncertain predictions.

## Recognised Gestures

| Number | Gesture |
|---|---|
| 0 | Closed fist |
| 1 | Index finger raised |
| 2 | Index and middle fingers raised |
| 3 | Index, middle and ring fingers raised |
| 4 | Four fingers raised, thumb folded |
| 5 | Open palm |

## Technologies Used

- Python
- OpenCV
- MediaPipe Tasks
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Matplotlib

## Project Structure

```text
hand_gesture_recognition/
│
├── data/
│   └── README.md
│
├── models/
│   ├── gesture_model.pkl
│   ├── hand_landmarker.task
│   └── README.md
│
├── src/
│   ├── camera.py
│   ├── hand_detection.py
│   ├── feature_extraction.py
│   ├── collect_data.py
│   ├── train_model.py
│   └── predict.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Enter the project directory:

```bash
cd hand_gesture_recognition
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate it on Windows:

```bash
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Ensure that the trained classifier and MediaPipe hand landmark model are available in the `models/` directory.

Run the real-time prediction program:

```bash
python src/predict.py
```

The webcam should open and display the detected hand, predicted number and confidence estimate.

Press `q` to close the application.

## Model Information

The project uses a Random Forest classifier trained on 63 numerical features extracted from 21 hand landmarks, with three coordinates (x, y and z) per landmark.

The training dataset was collected using both left and right hands.

The model uses handedness-aware mirror normalisation to reduce horizontal orientation differences between the two hands.

Prediction smoothing uses a rolling majority vote, while a confidence threshold helps identify uncertain predictions.

The trained model is provided in the `models/` directory.

**Note:** Scikit-learn models saved with Joblib should be loaded using a compatible environment and only from trusted sources.

## Dataset

The original development dataset consisted of:

- 600 left-hand samples.
- 180 right-hand samples.
- 780 combined samples.
- Six gesture classes.

The raw CSV datasets are not included in this repository. See `data/README.md` for information about collecting your own dataset.

## Limitations

- The classifier recognises only the six trained gestures.
- Performance may vary with lighting, camera quality, hand orientation and individual hand differences.
- Confidence values are model probability estimates and are not guaranteed measures of prediction correctness.
- Independent testing with additional users is recommended before using the system in a production environment.

## Future Improvements

- Extend recognition to additional gestures.
- Improve generalisation across different users.
- Explore deep learning approaches.
- Integrate gesture recognition with robotics and human-computer interaction systems.

## Author

Developed as a personal computer vision and machine learning project.