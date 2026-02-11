import cv2
import time
import psutil
import sys
import glob
from collections import Counter
from ultralytics import YOLO
import numpy as np


def startmodel():
    MODEL_PATH = "best.pt"

    # Dynamic video source
    if len(sys.argv) > 1:
        VIDEO_PATH = 0 if sys.argv[1] == "0" else sys.argv[1]
    else:
        videos = sorted(glob.glob("*.mp4"))
        if not videos:
            print("No .mp4 files found. Usage: python inference3.py <video_or_0_for_webcam>")
            sys.exit(1)
        elif len(videos) == 1:
            VIDEO_PATH = videos[0]
        else:
            print("Available videos:")
            for i, v in enumerate(videos):
                print(f"  [{i}] {v}")
            VIDEO_PATH = videos[int(input("Pick a video: ").strip())]

    print(f"Using: {VIDEO_PATH}")

    FRAME_SKIP = 1
    IMG_SIZE = 480
    CONF_THRES = 0.25

    print("[INFO] Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # Auto-select device
    device = "cuda" if model.device.type != "cpu" else "cpu"

    # Open video source
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("[ERROR] Failed to open video source.")
        sys.exit(1)

    frame_id = 0
    print("[INFO] Model started. Press 'q' to stop.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video or camera disconnected.")
                break

            frame_id += 1
            if frame_id % FRAME_SKIP != 0:
                continue

            start_time = time.time()

            results = model.predict(
                frame,
                imgsz=IMG_SIZE,
                conf=CONF_THRES,
                device=device,
                verbose=False
            )

            class_names = model.names
            labels = []

            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    cls_id = int(box.cls)
                    labels.append(class_names[cls_id])

            counts = dict(Counter(labels))

            # IMPORTANT: make frame writable
            annotated_frame = results[0].plot().copy()

            # FPS
            fps = 1.0 / max(time.time() - start_time, 1e-6)

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Counts: {counts}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("YOLOv8 Detection", annotated_frame)

            if frame_id % 50 == 0:
                cpu = psutil.cpu_percent()
                ram = psutil.virtual_memory().percent
                print(f"[INFO] CPU: {cpu}% | RAM: {ram}% | FPS: {fps:.2f}")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Exiting...")
                break

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Resources released. Program ended.")


if __name__ == "__main__":
    startmodel()

