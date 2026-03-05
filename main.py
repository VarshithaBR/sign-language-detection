import cv2
import mediapipe as mp
import numpy as np
import pickle

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

text = ""

while True:

    success, img = cap.read()
    if not success:
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            lm_list = []

            for lm in handLms.landmark:
                lm_list.append(lm.x)
                lm_list.append(lm.y)

            if len(lm_list) == 42:
                hand_input = np.array(lm_list).reshape(1, -1)

                prediction = model.predict(hand_input)

                text = prediction[0]

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.putText(img, f'Letter: {text}', (20,70),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)

    cv2.imshow("Sign Language Detection", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()