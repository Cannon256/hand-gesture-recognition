
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from feature_extraction import extract_features, flatten_features

# Paths
DATA_PATH = Path("data/right_hand_gestures.csv")
MODEL_PATH = "models/hand_landmarker.task"

# Collection settings
TARGET_SAMPLES = 30
GESTURES = range(6)

# Create data directory
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

# CSV columns
columns = [f"feature_{i}" for i in range(63)] + ["label"]

# Load existing right-hand data, if available
if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    if list(df.columns) != columns:
        raise ValueError("Existing CSV has an unexpected column structure.")
else:
    df = pd.DataFrame(columns=columns)

# Count existing samples per gesture
counts = {
    label: int((df["label"] == label).sum())
    for label in GESTURES
}

print("Existing right-hand samples:", counts)

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

selected_label = None
last_timestamp = 0

with HandLandmarker.create_from_options(options) as detector:

    camera = cv2.VideoCapture(0)

    try:
        while camera.isOpened():

            success, frame = camera.read()

            if not success:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = max(
                last_timestamp + 1,
                time.monotonic_ns() // 1_000_000
            )
            last_timestamp = timestamp

            result = detector.detect_for_video(mp_image, timestamp)

            hand_detected = False
            handedness_label = "None"

            if result.hand_landmarks:

                hand_detected = True
                hand_landmarks = result.hand_landmarks[0]

                if result.handedness and result.handedness[0]:
                    handedness_label = (
                        result.handedness[0][0].category_name
                    )

                for landmark in hand_landmarks:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            # Display status
            cv2.putText(
                frame,
                f"Detected hand: {handedness_label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            if selected_label is not None:
                cv2.putText(
                    frame,
                    f"Gesture: {selected_label} | "
                    f"Samples: {counts[selected_label]}/{TARGET_SAMPLES}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            cv2.putText(
                frame,
                "Keys 0-5: Select gesture | SPACE: Capture | Q: Quit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow("Right Hand Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif ord("0") <= key <= ord("5"):
                selected_label = key - ord("0")

                if counts[selected_label] >= TARGET_SAMPLES:
                    print("This gesture already has enough samples.")

            elif key == ord(" "):

                if selected_label is None:
                    print("Select a gesture first.")
                    continue

                if counts[selected_label] >= TARGET_SAMPLES:
                    print("Target already reached for this gesture.")
                    continue

                if not hand_detected:
                    print("No hand detected.")
                    continue

                if handedness_label != "Right":
                    print("Please show your right hand.")
                    continue

                features = extract_features(
                    hand_landmarks,
                    handedness_label
                )

                flat_features = np.asarray(
                    flatten_features(features),
                    dtype=np.float32
                )

                if flat_features.shape != (63,):
                    print("Invalid feature vector.")
                    continue

                if not np.isfinite(flat_features).all():
                    print("Invalid numerical features.")
                    continue

                new_row = pd.DataFrame(
                    [[*flat_features, selected_label]],
                    columns=columns
                )

                df = pd.concat([df, new_row], ignore_index=True)
                df.to_csv(DATA_PATH, index=False)

                counts[selected_label] += 1

                print(
                    f"Saved gesture {selected_label}: "
                    f"{counts[selected_label]}/{TARGET_SAMPLES}"
                )

                if all(
                    counts[label] >= TARGET_SAMPLES
                    for label in GESTURES
                ):
                    print("Right-hand collection completed!")
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()

print("Final sample counts:", counts)
print(f"Right-hand dataset saved to: {DATA_PATH}")
