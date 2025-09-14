import os
import cv2
from ultralytics import YOLO
import random
video = cv2.VideoCapture(0)

size = (1920, 1280)
output_video = cv2.VideoWriter(
    "F:\\MU_MINIPROJECT\\DETECTION\\kd.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    20,
    size
)

model_path = "C:\\Users\\Lenovo\\OneDrive\\Desktop\\detection\\weights\\best.pt"
model = YOLO(model_path)

threshold = 0.5
window_width = 900
window_height = 600


cv2.namedWindow('Object Detection', cv2.WINDOW_NORMAL)

while True:
    ret, frame = video.read()
    if not ret:
        
        break

    results = model(frame)[0]
    object_counts = {}

    
    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result
        if score > threshold:
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            border_size = 2
            font_size = 1
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, int(border_size))
            cv2.putText(frame, model.names[int(class_id)].upper(), (int(x1), int(y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_size, color, int(border_size), cv2.LINE_AA)

            object_name = model.names[int(class_id)].upper()
            object_counts[object_name] = object_counts.get(object_name, 0) + 1

    cv2.putText(frame, f'Objects: {object_counts}', (10, 30),
      
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    
    if object_counts:
        object_info = ', '.join([f'{name}: {count}' for name, count in object_counts.items()])
        cv2.setWindowTitle('Object Detection', f'Detected: {object_info}')

    

    cv2.resizeWindow('Object Detection', window_width, window_height)

   
    output_video.write(frame)

    
    cv2.imshow('Object Detection', frame)

   
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


output_video.release()
video.release()
cv2.destroyAllWindows()
