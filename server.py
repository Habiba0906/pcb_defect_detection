import os
import time
import threading
import cv2
import numpy as np
import requests
from flask import Flask, jsonify, Response, render_template_string
from ultralytics import YOLO
from supabase import create_client, Client

CAM_IP = "10.95.14.87"
PICO_IP = "10.95.14.90"

STREAM_URL = f"http://{CAM_IP}:81/stream"
PICO_URL = f"http://{PICO_IP}"

SUPABASE_URL = "https://iglmoqrtzucfptqrnzas.supabase.co/"
SUPABASE_KEY = "sb_publishable_wR7zWVH048Ba9Vgx5YczKQ_40d78S3V"
BUCKET_NAME = "defect-images"
TABLE_NAME = "pcb_inspections"

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

SAVE_DIR = "saved_pcbs"
os.makedirs(SAVE_DIR, exist_ok=True)

app = Flask(__name__)
model = YOLO("last.pt")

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
    "cloud_last_sync": "Never",
}
latest_jpeg = None
state_lock = threading.Lock()


def notify_pico(endpoint):
    try:
        resp = requests.get(f"{PICO_URL}{endpoint}", timeout=5.0)
        if resp.status_code == 200:
            with state_lock:
                system_state["pico_last_seen"] = time.strftime("%H:%M:%S")
            print(f"[PICO LINK] Sent '{endpoint}' successfully.")
    except Exception as e:
        print(f"[PICO ERROR] Could not reach Pico at {PICO_URL}{endpoint}: {e}")


def upload_to_supabase(payload, image_path=None):
    try:
        image_url = ""
        if image_path and os.path.exists(image_path):
            file_name = os.path.basename(image_path)
            with open(image_path, "rb") as f:
                supabase.storage.from_(BUCKET_NAME).upload(
                    path=file_name,
                    file=f,
                    file_options={"content-type": "image/jpeg"},
                )
            image_url = supabase.storage.from_(BUCKET_NAME).get_public_url(file_name)

        payload["image_url"] = image_url
        supabase.table(TABLE_NAME).insert(payload).execute()

        with state_lock:
            system_state["cloud_last_sync"] = time.strftime("%H:%M:%S")
        print(f"[CLOUD] Uploaded {payload['status']} record to Supabase.")
    except Exception as e:
        print(f"[CLOUD ERROR] Supabase upload failed: {e}")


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
    last_trigger_time = 0.0
    cooldown_seconds = 3.5

    cap = cv2.VideoCapture(STREAM_URL)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"[CAM] Waiting for stream at {STREAM_URL}...")
            cap.release()
            time.sleep(1.0)
            cap = cv2.VideoCapture(STREAM_URL)
            continue

        pcb_crop = get_pcb_crop(frame)

        if pcb_crop is not None:
            results = model(pcb_crop, conf=0.30, verbose=False)
            res = results.pop(0)
            detections = res.obb if res.obb is not None else res.boxes

            if detections is not None and len(detections) > 0:
                display_frame = res.plot(labels=True, conf=True)

                best_idx = int(detections.conf.argmax())
                cls_id = int(detections.cls[best_idx].item())
                conf = round(float(detections.conf[best_idx].item()), 2)
                defect_name = model.names[cls_id]

                with state_lock:
                    system_state["status"] = f"DEFECT: {defect_name}"
                    system_state["defect_detected"] = True
                    system_state["latest_defect"] = defect_name
                    system_state["confidence"] = conf

                if (time.time() - last_trigger_time) > cooldown_seconds:
                    with state_lock:
                        system_state["total_inspected"] += 1
                        system_state["total_defects"] += 1
                        system_state["defect_counts"][defect_name] += 1
                        ts = time.strftime("%H:%M:%S")
                        system_state["history"].insert(
                            0, {"time": ts, "defect": defect_name, "conf": conf}
                        )
                        system_state["history"] = system_state["history"][:10]
                        inspected_snapshot = system_state["total_inspected"]
                        defects_snapshot = system_state["total_defects"]

                    img_path = os.path.join(SAVE_DIR, f"defect_{int(time.time())}.jpg")
                    cv2.imwrite(img_path, display_frame)

                    threading.Thread(target=notify_pico, args=("/defect",), daemon=True).start()

                    cloud_payload = {
                        "status": "DEFECT",
                        "defect_type": defect_name,
                        "confidence": conf,
                        "total_inspected": inspected_snapshot,
                        "total_defects": defects_snapshot,
                    }
                    threading.Thread(
                        target=upload_to_supabase,
                        args=(cloud_payload, img_path),
                        daemon=True,
                    ).start()

                    last_trigger_time = time.time()
                    cooldown_seconds = 13.5
            else:
                display_frame = pcb_crop.copy()
                with state_lock:
                    system_state["status"] = "PCB OK - Pass"
                    system_state["defect_detected"] = False
                    system_state["latest_defect"] = "None"
                    system_state["confidence"] = 0.0

                if (time.time() - last_trigger_time) > cooldown_seconds:
                    with state_lock:
                        system_state["total_inspected"] += 1
                        inspected_snapshot = system_state["total_inspected"]
                        defects_snapshot = system_state["total_defects"]

                    threading.Thread(target=notify_pico, args=("/good",), daemon=True).start()

                    cloud_payload = {
                        "status": "PASS",
                        "defect_type": "None",
                        "confidence": 0.0,
                        "total_inspected": inspected_snapshot,
                        "total_defects": defects_snapshot,
                    }
                    threading.Thread(
                        target=upload_to_supabase,
                        args=(cloud_payload, None),
                        daemon=True,
                    ).start()

                    last_trigger_time = time.time()
                    cooldown_seconds = 3.5
        else:
            display_frame = frame.copy()
            with state_lock:
                system_state["status"] = "Waiting for PCB"
                system_state["defect_detected"] = False

        _, buffer = cv2.imencode(".jpg", display_frame)
        latest_jpeg = buffer.tobytes()


@app.route("/pico/status")
def pico_status():
    with state_lock:
        system_state["pico_last_seen"] = time.strftime("%H:%M:%S")
        return jsonify({
            "defect": system_state["defect_detected"],
            "type": system_state["latest_defect"],
            "confidence": system_state["confidence"],
        })


@app.route("/api/data")
def api_data():
    with state_lock:
        return jsonify(system_state)


@app.route("/video_feed")
def video_feed():
    crlf = bytes([13, 10])
    header = b"--frame" + crlf + b"Content-Type: image/jpeg" + crlf + crlf

    blank = np.zeros((320, 480, 3), dtype=np.uint8)
    cv2.putText(blank, "Waiting for ESP32-CAM...", (45, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    _, blank_buf = cv2.imencode(".jpg", blank)
    placeholder = blank_buf.tobytes()

    def generate():
        while True:
            frame_bytes = latest_jpeg if latest_jpeg is not None else placeholder
            yield header + frame_bytes + crlf
            time.sleep(0.08)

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
      <h3>System Status &amp; Telemetry</h3>
      <p>Status: <span id="status" class="badge-ok">Loading...</span></p>
      <p>Pico 2 W Heartbeat: <strong id="pico">Never</strong> | Cloud Sync: <strong id="cloud">Never</strong></p>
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
      document.getElementById('cloud').textContent = data.cloud_last_sync;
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
    worker = threading.Thread(target=camera_ai_worker, daemon=True)
    worker.start()
    print("Dashboard running at: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
