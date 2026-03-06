import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import os

cap = cv2.VideoCapture(0)

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')





box_x = 200
box_y = 200
thumb_hitboxHeight = 20
thumb_hitboxwidth = 20

index_hitboxHeight = 20
index_hitboxwidth = 20
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)
hold = False
detector = vision.HandLandmarker.create_from_options(options)

while True:
    
    
    
    ret, frame = cap.read()
    if not ret:
        print("No frame")
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

   
    timestamp = int(time.time() * 1000)

    detection_result = detector.detect_for_video(mp_image, timestamp)


    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            for landmark in hand_landmarks:
             h, w, _ = frame.shape
             x = int(landmark.x * w)
             y = int(landmark.y * h)
             
             Thumb_hitboxX = hand_landmarks[4].x * w 
             thumb_hitboxY = hand_landmarks[4].y * h + 100

            
             midpointY = (hand_landmarks[4].y + hand_landmarks[8].y) / 2 * h

             index_hitboxX = hand_landmarks[8].x * w
             index_hitboxY = hand_landmarks[8].y * h + 100

             if index_hitboxX + index_hitboxwidth  >= Thumb_hitboxX and   index_hitboxX <= Thumb_hitboxX + thumb_hitboxwidth and index_hitboxY + index_hitboxHeight >= thumb_hitboxY and index_hitboxY <= thumb_hitboxY + thumb_hitboxHeight:
                    hold = True
                    Hold_hitboxX = int(Thumb_hitboxX)
                    Hold_hitboxY = int(midpointY)  
                    Hold_hitboxW = int(thumb_hitboxwidth)
                    Hold_hitboxH = int(thumb_hitboxHeight)
                    

             if hold  and Hold_hitboxX < box_x + 50  and   Hold_hitboxX + Hold_hitboxW > box_x and Hold_hitboxY < box_y + 50 and Hold_hitboxY + Hold_hitboxH > box_y:
                    box_x = Hold_hitboxX
                    box_y = Hold_hitboxY
                    print("Holding")
                           
             
             
             
             cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
    cv2.rectangle(frame, (box_x, box_y), (box_x + 50, box_y + 50), (0, 255, 0), -1)
    
    cv2.imshow("Phone Cam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()