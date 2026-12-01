#new
import os
import time
import threading
import cv2
import numpy as np
import requests
from flask import Flask, jsonify, Response, render_template_string
from ultralytics import YOLO

CAM_IP = "192.168.137.50"
CAPTURE_URL = f"http://{CAM_IP}/capture"

SAVE_DIR = "saved_pcbs"
os.makedirs(SAVE_DIR, exist_ok=True)

app = Flask(__name__)
model = YOLO("last.pt")
session = requests.Session()

# Shared state between Camera/AI thread, Pico 2 W, and Web Dashboard
system_state = {
    "status": "Waiting for PCB",
    "defect_detected": False,
    "latest_defect": "None",
    "confidence": 0.0,
    "total_inspected": 0,
    "total_defects": 0,
    "defect_counts": {name: 0 for name in model.names.values()},
    "history": [],
    "pico_last_seen": "Never",
}
latest_jpeg = None
state_lock = threading.Lock()


def get_pcb_crop(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width, _ = frame.shape

    lower_tan = np.array((15, 35, 70), dtype=np.uint8)
    upper_tan = np.array((40, 220, 235), dtype=np.uint8)
    lower_green = np.array((35, 40, 40), dtype=np.uint8)
    upper_green = np.array((90, 255, 255), dtype=np.uint8)

    mask = cv2.bitwise_or(
        cv2.inRange(hsv, lower_tan, upper_tan),
        cv2.inRange(hsv, lower_green, upper_green),
    )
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


def camera_ai_worker():
    global latest_jpeg
    last_log_time = 0

    while True:
        try:
            resp = session.get(CAPTURE_URL, timeout=6)
            img_np = np.frombuffer(resp.content, dtype=np.uint8)
            frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            pcb_crop = get_pcb_crop(frame)

            if pcb_crop is not None:
                results = model(pcb_crop, conf=0.45, verbose=False)
                res = results.pop(0)
                detections = res.obb if res.obb is not None else res.boxes

                if detections is not None and len(detections) > 0:
                    display_frame = res.plot(labels=True, conf=True)
                    cls_id = int(detections.cls.item())
                    conf = round(float(detections.conf.item()), 2)
                    defect_name = model.names[cls_id]

                    with state_lock:
                        system_state["status"] = f"DEFECT: {defect_name}"
                        system_state["defect_detected"] = True
                        system_state["latest_defect"] = defect_name
                        system_state["confidence"] = conf

                        if time.time() - last_log_time > 3.0:
                            system_state["total_inspected"] += 1
                            system_state["total_defects"] += 1
                            system_state["defect_counts"][defect_name] += 1
                            ts = time.strftime("%H:%M:%S")
                            system_state["history"].insert(
                                0, {"time": ts, "defect": defect_name, "conf": conf}
                            )
                            system_state["history"] = system_state["history"][:10]
                            cv2.imwrite(
                                os.path.join(SAVE_DIR, f"defect_{int(time.time())}.jpg"),
                                display_frame,
                            )
                            last_log_time = time.time()
                else:
                    display_frame = pcb_crop.copy()
                    with state_lock:
                        system_state["status"] = "PCB OK - Pass"
                        system_state["defect_detected"] = False
                        system_state["latest_defect"] = "None"
                        system_state["confidence"] = 0.0
                        if time.time() - last_log_time > 3.0:
                            system_state["total_inspected"] += 1
                            last_log_time = time.time()
            else:
                display_frame = frame.copy()
                with state_lock:
                    system_state["status"] = "Waiting for PCB"
                    system_state["defect_detected"] = False

            _, buffer = cv2.imencode(".jpg", display_frame)
            latest_jpeg = buffer.tobytes()
            time.sleep(0.2)

        except Exception as e:
            print("Camera fetch retry:", e)
            time.sleep(1.0)


# --- Endpoints for Pico 2 W and Web Dashboard ---

@app.route("/pico/status")
def pico_status():
    """Pico 2 W polls this endpoint to know whether to trigger an alert/actuator"""
    with state_lock:
        system_state["pico_last_seen"] = time.strftime("%H:%M:%S")
        return jsonify({
            "defect": system_state["defect_detected"],
            "type": system_state["latest_defect"],
            "confidence": system_state["confidence"],
        })


@app.route("/api/data")
def api_data():
    """Live JSON feed for the web dashboard"""
    with state_lock:
        return jsonify(system_state)


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            if latest_jpeg is not None:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + latest_jpeg
                    + b"\r\n"
                )
            time.sleep(0.2)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>PCB Defect Detection Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 20px; }
    .grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; }
    .card { background: #1e293b; padding: 18px; border-radius: 10px; }
    .badge-ok { background: #16a34a; padding: 8px 14px; border-radius: 6px; font-weight: bold; }
    .badge-err { background: #dc2626; padding: 8px 14px; border-radius: 6px; font-weight: bold; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    td, th { border-bottom: 1px solid #334155; padding: 8px; text-align: left; }
    img { width: 100%; border-radius: 8px; border: 2px solid #334155; }
  </style>
</head>
<body>
  <h2>Automated PCB Defect Detection Dashboard</h2>
  <div class="grid">
    <div class="card">
      <h3>Live AI Inspection Feed</h3>
      <img src="/video_feed" alt="Live Feed">
    </div>
    <div class="card">
      <h3>System Status & Telemetry</h3>
      <p>Status: <span id="status" class="badge-ok">Loading...</span></p>
      <p>Pico 2 W Heartbeat: <strong id="pico">Never</strong></p>
      <p>Total Inspected: <strong id="inspected">0</strong> | Total Defects: <strong id="defects">0</strong></p>
      <h4>Recent Defect Log</h4>
      <table>
        <thead><tr><th>Time</th><th>Defect Class</th><th>Confidence</th></tr></thead>
        <tbody id="history"></tbody>
      </table>
    </div>
  </div>
  <script>
    setInterval(async () => {
      const res = await fetch('/api/data');
      const data = await res.json();
      const st = document.getElementById('status');
      st.textContent = data.status;
      st.className = data.defect_detected ? 'badge-err' : 'badge-ok';
      document.getElementById('pico').textContent = data.pico_last_seen;
      document.getElementById('inspected').textContent = data.total_inspected;
      document.getElementById('defects').textContent = data.total_defects;
      document.getElementById('history').innerHTML = data.history
        .map(r => `<tr><td>${r.time}</td><td>${r.defect}</td><td>${r.conf}</td></tr>`)
        .join('');
    }, 600);
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


if __name__ == "__main__":
    t = threading.Thread(target=camera_ai_worker, daemon=True)
    t.start()
    print("Dashboard running at: http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)
