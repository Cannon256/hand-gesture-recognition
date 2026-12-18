import time
from collections import Counter, deque

import cv2
import joblib
import mediapipe as mp
import numpy as np

from feature_extraction import extract_features, flatten_features

# Load trained model
model = joblib.load("models/gesture_model.pkl")

# Initialise MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)


# Start detection
with HandLandmarker.create_from_options(options) as detector:
       
    prediction_history = deque(maxlen=7)
    CONFIDENCE_THRESHOLD = 65.0

    camera = cv2.VideoCapture(0)

    try:
        while camera.isOpened():

            success, frame = camera.read()

            if not success:
                break

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = time.monotonic_ns() // 1_000_000

            result = detector.detect_for_video(
                mp_image, timestamp
            )

            if result.hand_landmarks:
                
                hand_landmarks = result.hand_landmarks[0]                

                # Extract features
                handedness = result.handedness[0][0].category_name

                features = extract_features(
    hand_landmarks,
    handedness
)

                flat_features = np.asarray(
    flatten_features(features),
    dtype=np.float32
)

                if flat_features.shape == (63,) and np.isfinite(flat_features).all():
                    input_data = flat_features.reshape(1, -1)

                    prediction = model.predict(input_data)[0]
                    probabilities = model.predict_proba(input_data)[0]

                    confidence = np.max(probabilities) * 100

                    if confidence >= CONFIDENCE_THRESHOLD:

        # Store confident predictions
                        prediction_history.append(prediction)

        # Find the most frequent prediction
                        counts = Counter(prediction_history)

                        smoothed_prediction = counts.most_common(1)[0][0]

                        cv2.putText(
                            frame,
                            f"Number: {smoothed_prediction}",
                            (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2
                        )

                    else:

                        cv2.putText(
            frame,
            "Uncertain",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

                    cv2.putText(
                        frame,
                        f"Confidence: {confidence:.1f}%",
                        (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                # Draw landmarks
                for landmark in hand_landmarks:

                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

            else:
                prediction_history.clear()

                cv2.putText(
                    frame,
                    "No hand detected",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Hand Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
