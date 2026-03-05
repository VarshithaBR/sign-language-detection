import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not working!")
    exit()

label = input("Enter alphabet to collect (A-Z): ").strip().upper()

if len(label) != 1 or not label.isalpha():
    print("Invalid input! Please enter a single alphabet (A-Z).")
    exit()

if not os.path.exists("data"):
    os.makedirs("data")

file_path = "data/dataset.csv"

print("Camera started. Show your hand sign.")
print("Press ESC to stop collection.")

while True:
    success, img = cap.read()
    if not success:
        print("Failed to read from camera.")
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            landmark_list = []

            for lm in handLms.landmark:
                landmark_list.append(lm.x)
                landmark_list.append(lm.y)

            landmark_list.append(label)

            with open(file_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(landmark_list)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.putText(img, f'Collecting: {label}', (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Data Collection", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()