import time

import cv2
import mediapipe as mp

# Initialise MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# Configure detector
options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Start detector and webcam
with HandLandmarker.create_from_options(options) as detector:
        
    camera = cv2.VideoCapture(0)

    try:
        while camera.isOpened():
            
            start_time = time.perf_counter()
            success, frame = camera.read()

            if not success:
                print("Failed to capture frame")
                break

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            # Convert to MediaPipe image format
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Timestamp in milliseconds
            timestamp = int(time.monotonic() * 1000)

            # Detect hand
            result = detector.detect_for_video(
                mp_image, timestamp
            )

            # Draw detected landmarks
            if result.hand_landmarks:
                
                hand_count = len(result.hand_landmarks)
                message = f"HANDS DETECTED: {hand_count}"

                cv2.putText(frame,
                            message,
                            (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                             1,
                            (70,50,50),
                            2)    
                
                for hand_landmarks in result.hand_landmarks:

                    for landmark in hand_landmarks:

                        x = max(0, min(int(landmark.x * frame.shape[1]), frame.shape[1] - 1))
                        y = max(0, min(int(landmark.y * frame.shape[0]), frame.shape[0] - 1))

                        cv2.circle(
                            frame,
                            (x, y),
                            3,
                            (0, 255, 0),
                            -1)
                    for start, end in connections:
                        x1 = max(0, min(int(hand_landmarks[start].x * frame.shape[1]), frame.shape[1] - 1))
                        y1 = max(0, min(int(hand_landmarks[start].y * frame.shape[0]), frame.shape[0] - 1))            
                        
                    
                        x2 = max(0, min(int(hand_landmarks[end].x * frame.shape[1]), frame.shape[1] - 1))
                        y2 = max(0, min(int(hand_landmarks[end].y * frame.shape[0]), frame.shape[0] - 1))
                    
                        cv2.line(frame,
                                (x1, y1),
                                (x2, y2),
                                (255, 0, 0),
                                2)
            else:
                cv2.putText(frame,
                            "NO HAND DETECTED",
                            (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0,0,200),
                            2)
            
            elapsed = time.perf_counter() - start_time
            fps = 1 / elapsed if elapsed > 0 else 0
            cv2.putText(frame,
                        f"FPS: {fps:.1f}",
                        (50,70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)
            
                
            cv2.imshow("Hand Detection", frame)   
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
