import math


def extract_features(hand_landmarks, handedness):

    wrist = hand_landmarks[0]

    d = math.sqrt(
        (hand_landmarks[9].x - wrist.x) ** 2 +
        (hand_landmarks[9].y - wrist.y) ** 2 +
        (hand_landmarks[9].z - wrist.z) ** 2
    )

    if d == 0:
        return [(0.0, 0.0, 0.0)] * 21

    features = []

    for landmark in hand_landmarks:

        x = (landmark.x - wrist.x) / d
        y = (landmark.y - wrist.y) / d
        z = (landmark.z - wrist.z) / d

        if handedness == "Right":
            x = -x

        features.append((x, y, z))

    return features

def flatten_features(features):
    return [coord for landmark in features for coord in landmark]