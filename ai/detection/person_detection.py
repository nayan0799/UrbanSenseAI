import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests
from ultralytics import YOLO

from ai.gps.gps import GPS


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "yolo11n.pt"
EVIDENCE_DIR = ROOT / "backend" / "detections"

BACKEND_URL = os.getenv(
    "SMARTBUS_BACKEND_URL",
    "http://127.0.0.1:8000"
)

CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.50
COOLDOWN_SECONDS = 5
BUS_ID = "BUS-001"

EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading YOLO model...")
    model = YOLO(str(MODEL_PATH))

    print("Connecting GPS...")
    gps = GPS(mode=os.getenv("SMARTBUS_GPS_MODE", "mock"))

    print("Opening laptop camera...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        gps.close()
        raise SystemExit("ERROR: Laptop camera could not be opened.")

    print("Laptop camera connected.")
    print("Person detection started.")
    print("Press Q to stop.")

    last_upload = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                print("Camera frame unavailable.")
                break

            results = model(
                frame,
                conf=CONFIDENCE_THRESHOLD,
                verbose=False
            )

            annotated_frame = results[0].plot()
            persons = []

            if results[0].boxes is not None:
                for box in results[0].boxes:
                    class_id = int(box.cls[0])

                    if model.names[class_id] == "person":
                        persons.append(float(box.conf[0]))

            now = time.time()
            gps_data = gps.read()

            latitude = gps_data.get("latitude")
            longitude = gps_data.get("longitude")

            gps_text = (
                f"GPS: {latitude:.6f}, {longitude:.6f}"
                if latitude is not None and longitude is not None
                else "GPS: NO FIX"
            )

            if persons:
                best_confidence = max(persons)

                cv2.putText(
                    annotated_frame,
                    f"PERSON DETECTED: {best_confidence * 100:.1f}%",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                if now - last_upload >= COOLDOWN_SECONDS:
                    timestamp = datetime.now().strftime(
                        "%Y%m%d_%H%M%S_%f"
                    )

                    filename = f"person_{timestamp}.jpg"
                    evidence_path = EVIDENCE_DIR / filename

                    if not cv2.imwrite(
                        str(evidence_path),
                        frame
                    ):
                        print("Could not save evidence photo.")
                    else:
                        try:
                            with evidence_path.open("rb") as photo:
                                response = requests.post(
                                    f"{BACKEND_URL}/incidents",
                                    data={
                                        "type": "person",
                                        "latitude": latitude,
                                        "longitude": longitude,
                                        "confidence": best_confidence,
                                        "time": datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                        "status": "Pending",
                                        "bus_id": BUS_ID
                                    },
                                    files={
                                        "photo": (
                                            filename,
                                            photo,
                                            "image/jpeg"
                                        )
                                    },
                                    timeout=20
                                )

                            response.raise_for_status()
                            result = response.json()

                            print("\nPERSON DETECTED")
                            print("Confidence:", round(best_confidence * 100, 1), "%")
                            print("GPS:", latitude, longitude)
                            print("Incident ID:", result.get("id"))
                            print("Photo:", result.get("photo"))

                            last_upload = now

                        except requests.RequestException as error:
                            print("Backend upload failed:", error)
                            print("Evidence retained:", evidence_path)

            else:
                cv2.putText(
                    annotated_frame,
                    "Scanning for people...",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

            cv2.putText(
                annotated_frame,
                gps_text,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "AI Smart Bus - Laptop Person Detection",
                annotated_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        gps.close()
        cv2.destroyAllWindows()
        print("Person detection stopped.")


if __name__ == "__main__":
    main()
