import os
import time

import cv2
import requests
from ultralytics import YOLO

from ..config import *

SOURCE = (
    int(os.getenv("SMARTBUS_CAMERA", "0"))
    if os.getenv("SMARTBUS_CAMERA", "0").isdigit()
    else os.getenv("SMARTBUS_CAMERA", "0")
)

BUS_ID = os.getenv("SMARTBUS_BUS_ID", "BUS-001")


def get_live_gps():
    """Read the latest GPS location from the existing FastAPI GPS endpoint."""
    try:
        response = requests.get(
            f"{BACKEND_URL.rstrip('/')}/api/gps/{BUS_ID}",
            timeout=2
        )
        response.raise_for_status()

        location = response.json()

        return {
            "latitude": float(location["latitude"]),
            "longitude": float(location["longitude"])
        }

    except (requests.RequestException, KeyError, TypeError, ValueError) as ex:
        print("GPS unavailable:", ex)
        return None


def send_event(event):
    try:
        response = requests.post(
            BACKEND_URL.rstrip("/") + "/api/events",
            json=event,
            timeout=2
        )
        response.raise_for_status()
        print("Detection event uploaded:", event["label"])
        return True

    except requests.RequestException as ex:
        print("Backend event upload failed:", ex)
        return False


def load_models():
    models = [YOLO(str(DEFAULT_MODEL_PATH))]

    if CUSTOM_MODEL_PATH.exists():
        custom = YOLO(str(CUSTOM_MODEL_PATH))
        names = {str(v).lower() for v in custom.names.values()}

        if names & ROAD_HAZARD_CLASSES:
            models.append(custom)
            print("Custom road-hazard model loaded:", custom.names)
        else:
            print("Custom model has no supported road-hazard classes.")

    else:
        print("Custom model missing. Vehicle detection only.")

    return models


def main():
    models = load_models()

    cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():
        raise RuntimeError(f"Camera could not be opened: {SOURCE}")

    last = {}
    counts = {name: 0 for name in VEHICLE_CLASSES}

    print("AI detection started.")
    print("Camera:", SOURCE)
    print("Bus:", BUS_ID)

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                print("Camera frame could not be read.")
                break

            for model in models:
                for result in model(frame, verbose=False):
                    if result.boxes is None:
                        continue

                    for box in result.boxes:
                        confidence = float(box.conf[0])

                        if confidence < CONFIDENCE:
                            continue

                        class_id = int(box.cls[0])
                        name = str(model.names[class_id]).lower()

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0]
                        )

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"{name} {confidence:.0%}",
                            (x1, max(25, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 0),
                            2
                        )

                        if name in VEHICLE_CLASSES:
                            counts[name] += 1

                        event_kind = (
                            "vehicle"
                            if name in VEHICLE_CLASSES
                            else (
                                "road_hazard"
                                if name in ROAD_HAZARD_CLASSES
                                else "object"
                            )
                        )

                        now = time.time()
                        key = f"{event_kind}:{name}"

                        if (
                            event_kind != "object"
                            and now - last.get(key, 0)
                            >= EVENT_COOLDOWN_SECONDS
                        ):
                            last[key] = now

                            location = get_live_gps()

                            if location is None:
                                print(
                                    f"Skipping {name} event: "
                                    "no fresh GPS location."
                                )
                                continue

                            send_event({
                                "event_type": event_kind,
                                "label": name,
                                "confidence": confidence,
                                "latitude": location["latitude"],
                                "longitude": location["longitude"],
                                "metadata": {
                                    "bbox": [x1, y1, x2, y2]
                                }
                            })

            y = 30

            for name, count in counts.items():
                cv2.putText(
                    frame,
                    f"{name}: {count}",
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
                y += 25

            cv2.imshow("UrbanSenseAI - AI Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
