import os
import time
import cv2
import numpy as np
import requests
from ultralytics import YOLO

CAM_IP = "192.168.137.50"
PICO_IP = "10.95.14.90"

CAPTURE_URL = "http://" + CAM_IP + "/capture"
PICO_URL = "http://" + PICO_IP

SAVE_DIR = "saved_pcbs"
os.makedirs(SAVE_DIR, exist_ok=True)

from pathlib import Path
MODEL_PATH = Path(__file__).resolve().parent.parent / "last.pt"
model = YOLO(str(MODEL_PATH))
last_action_time = 0
session = requests.Session()

print("Model task:", model.task)
print("Model classes:", model.names)
print("System running! Press [S] to save photo | [Q] to quit")


def get_pcb_crop(frame):
    """Finds the tan/yellowish/green PCB board and crops out the background"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width, _ = frame.shape

    # Detect yellowish/tan FR1 boards as well as green/blue solder masks
    lower_tan = np.array((15, 35, 70), dtype=np.uint8)
    upper_tan = np.array((40, 220, 235), dtype=np.uint8)

    lower_green = np.array((35, 40, 40), dtype=np.uint8)
    upper_green = np.array((90, 255, 255), dtype=np.uint8)

    mask = cv2.bitwise_or(
        cv2.inRange(hsv, lower_tan, upper_tan),
        cv2.inRange(hsv, lower_green, upper_green),
    )

    # Clean noise and find the largest rectangular PCB contour
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < (height * width * 0.15):
        return None

    x, y, w, h = cv2.boundingRect(largest)
    return frame[y : y + h, x : x + w]


while True:
    try:
        response = session.get(CAPTURE_URL, timeout=8)
        img_np = np.frombuffer(response.content, dtype=np.uint8)
        frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

        if frame is None:
            continue

        pcb_crop = get_pcb_crop(frame)

        if pcb_crop is not None:
            # conf=0.45 removes low-confidence false background labels
            results = model(pcb_crop, conf=0.45, verbose=False)
            res = results.pop(0)

            # Support both OBB models (res.obb) and standard boxes (res.boxes)
            detections = res.obb if res.obb is not None else res.boxes

            if detections is not None and len(detections) > 0:
                annotated_frame = res.plot(labels=True, conf=True)
                first_class_id = int(detections.cls[0].item())
                confidence = float(detections.conf[0].item())
                defect_name = model.names[first_class_id]

                if time.time() - last_action_time > 3.0:
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(os.path.join(SAVE_DIR, f"defect_raw_{timestamp}.jpg"), frame)
                    cv2.imwrite(os.path.join(SAVE_DIR, f"defect_labeled_{timestamp}.jpg"), annotated_frame)

                    print(f"Defect detected: {defect_name} ({confidence:.2f})! Sending signal to Pico...")
                    try:
                        session.get(PICO_URL + "/defect", timeout=0.5)
                    except Exception as e:
                        print("Could not reach Pico:", e)
                    last_action_time = time.time()
            else:
                annotated_frame = pcb_crop.copy()
                cv2.putText(
                    annotated_frame,
                    "PCB Detected - No Defects",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
        else:
            annotated_frame = frame.copy()
            cv2.putText(
                annotated_frame,
                "Waiting for PCB...",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )

        cv2.putText(
            annotated_frame,
            "[S] Save Photo | [Q] Quit",
            (15, annotated_frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

        cv2.imshow("PCB Defect Detection System", annotated_frame)
        time.sleep(0.25)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            manual_path = os.path.join(SAVE_DIR, f"pcb_manual_{timestamp}.jpg")
            cv2.imwrite(manual_path, frame)
            print(f"Saved photo to: {manual_path}")
        elif key == ord("q"):
            break

    except requests.exceptions.Timeout:
        print("Camera slow to respond, retrying...")
        time.sleep(1.0)
    except Exception as e:
        print("Temporary error:", e)
        time.sleep(0.5)

cv2.destroyAllWindows()
