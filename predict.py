import cv2
import mediapipe as mp
import joblib
import pyttsx3
import time

# -----------------------------
# Load AI Model
# -----------------------------
model = joblib.load("model/sign_model.pkl")

# -----------------------------
# Text-to-Speech
# -----------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)

last_prediction = ""
last_spoken_time = 0

# Sentence storage
sentence = []

# -----------------------------
# MediaPipe Hands
# -----------------------------
mpHands = mp.solutions.hands

hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils

# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand landmarks
            mpDraw.draw_landmarks(
                frame,
                hand_landmarks,
                mpHands.HAND_CONNECTIONS
            )

            # Extract landmarks
            landmarks = []

            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # Predict sign
            prediction = model.predict([landmarks])[0]

            confidence = max(
                model.predict_proba([landmarks])[0]
            ) * 100

            current_time = time.time()

            # Speak only when prediction changes
            if prediction != last_prediction and current_time - last_spoken_time > 1:

                engine.say(prediction)
                engine.runAndWait()

                sentence.append(prediction)

                # Keep last 10 words
                if len(sentence) > 10:
                    sentence.pop(0)

                last_prediction = prediction
                last_spoken_time = current_time

            # Prediction
            cv2.putText(
                frame,
                f"Prediction : {prediction}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )

            # Confidence
            cv2.putText(
                frame,
                f"Confidence : {confidence:.2f}%",
                (20,80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,0,0),
                2
            )

            # Sentence
            cv2.putText(
                frame,
                "Sentence:",
                (20,130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2
            )

            cv2.putText(
                frame,
                " ".join(sentence),
                (20,170),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2
            )

    else:

        cv2.putText(
            frame,
            "Show Your Hand",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,0,255),
            2
        )

    cv2.imshow("AI Sign Language Analyzer", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()