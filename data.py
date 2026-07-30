import cv2
import mediapipe as mp
import csv
import os

# Ask for the gesture name
label = input("Enter gesture name (Hello/Yes/No/): ")

# Create dataset folder if it doesn't exist
os.makedirs("dataset", exist_ok=True)

filename = f"dataset/{label}.csv"

mpHands = mp.solutions.hands
hands = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

count = 0

with open(filename, "a", newline="") as f:
    writer = csv.writer(f)

    while True:

        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mpDraw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mpHands.HAND_CONNECTIONS
                )

                landmarks = []

                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                writer.writerow(landmarks)

                count += 1

                cv2.putText(
                    frame,
                    f"Samples: {count}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Collect Data", frame)

        key = cv2.waitKey(1)

        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print(f"Saved {count} samples to {filename}")