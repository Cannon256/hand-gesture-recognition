import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from feature_extraction import extract_features, flatten_features

# Configuration
NUM_HANDS = 1
TARGET_PER_CLASS = 100

DATASET_PATH = Path("data/gestures.csv")
DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

HEADER = [f"feature_{i}" for i in range(63)] + ["label"]

# Track samples collected for each gesture
sample_counts = {i: 0 for i in range(6)}


# Initialise or validate CSV
if not DATASET_PATH.exists():

    with open(DATASET_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)

else:

    with open(DATASET_PATH, "r", newline="") as file:
        reader = csv.reader(file)

        existing_header = next(reader, None)

        if existing_header != HEADER:
            raise ValueError(
                "Dataset header does not match expected format. "
                "Back up or correct the existing CSV."
            )

        for row in reader:
            if len(row) == 64:
                try:
                    label = int(float(row[-1]))
                    if label in sample_counts:
                        sample_counts[label] += 1
                except ValueError:
                    continue


# MediaPipe configuration
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=NUM_HANDS
)


with HandLandmarker.create_from_options(options) as detector:

    camera = cv2.VideoCapture(0)

    selected_label = None

    try:

        while camera.isOpened():

            success, frame = camera.read()

            if not success:
                print("Camera capture failed.")
                break

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            result = detector.detect_for_video(
                mp_image, timestamp_ms
            )

            hand_detected = bool(result.hand_landmarks)

            if hand_detected:

                hand_landmarks = result.hand_landmarks[0]

                features = extract_features(hand_landmarks)

                flat_features = np.asarray(
                    flatten_features(features),
                    dtype=np.float32
                )

                for landmark in hand_landmarks:

                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])

                    cv2.circle(
                        frame, (x, y), 4, (0, 255, 0), -1
                    )

            # Display selected gesture
            label_text = (
                f"Selected gesture: {selected_label}"
                if selected_label is not None
                else "Press 0-5 to select gesture"
            )

            cv2.putText(
                frame, label_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            # Display sample counts
            count_text = " | ".join(
                f"{i}:{sample_counts[i]}" for i in range(6)
            )

            cv2.putText(
                frame, count_text, (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Hand detected: {hand_detected}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2
            )

            cv2.imshow("Dataset Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            # Select gesture
            if ord('0') <= key <= ord('5'):

                selected_label = int(chr(key))

            # Capture sample
            elif key == ord(' '):

                if not hand_detected:
                    print("No hand detected.")

                elif selected_label is None:
                    print("Select a gesture first.")

                elif sample_counts[selected_label] >= TARGET_PER_CLASS:
                    print("This gesture has reached its target.")

                elif (
                    flat_features.shape != (63,)
                    or not np.isfinite(flat_features).all()
                ):
                    print("Invalid feature vector.")

                else:

                    row = flat_features.tolist() + [selected_label]

                    with open(
                        DATASET_PATH, "a", newline=""
                    ) as file:

                        writer = csv.writer(file)
                        writer.writerow(row)

                    sample_counts[selected_label] += 1

                    print(
                        f"Gesture {selected_label}: "
                        f"{sample_counts[selected_label]}/{TARGET_PER_CLASS}"
                    )

            elif key == ord('q'):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
