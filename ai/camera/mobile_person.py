
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests
from ultralytics import YOLO

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "yolo11n.pt"
EVIDENCE_DIR = ROOT / "backend" / "detections"

CAMERA_URL = os.getenv(
    "SMARTBUS_CAMERA_URL",
    "http://10.209.247.53:8080/video"
)

BACKEND_URL = os.getenv(
    "SMARTBUS_BACKEND_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

BUS_ID = os.getenv(
    "SMARTBUS_BUS_ID",
    "BUS-001"
)

CONFIDENCE_THRESHOLD = 0.50

TRACK_RETRY_SECONDS = 5

GPS_POLL_INTERVAL = 1.0
GPS_MAX_AGE_SECONDS = 10.0

EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# PERSON CLASS
# ============================================================

def get_person_class_id(model):

    names = model.names

    if isinstance(names, dict):

        for class_id, name in names.items():

            if name == "person":
                return int(class_id)

    else:

        for class_id, name in enumerate(names):

            if name == "person":
                return class_id

    raise RuntimeError(
        "Person class not found in YOLO model."
    )

# ============================================================
# ANDROID GPS THROUGH FASTAPI
# ============================================================

def get_live_gps(session):

    url = f"{BACKEND_URL}/api/gps/{BUS_ID}"

    try:

        response = session.get(
            url,
            timeout=2
        )

        response.raise_for_status()

        data = response.json()

        latitude = float(data["latitude"])
        longitude = float(data["longitude"])
        accuracy = float(data["accuracy"])
        time_difference = float(data["time_difference"])

        if not -90 <= latitude <= 90:
            return None

        if not -180 <= longitude <= 180:
            return None

        if accuracy > 25:
            return None

        if time_difference < 0 or time_difference > GPS_MAX_AGE_SECONDS:
            return None

        return {
            "latitude": latitude,
            "longitude": longitude,
            "accuracy": accuracy,
            "timestamp": data["timestamp"],
            "time_difference": time_difference
        }

    except (
        requests.RequestException,
        KeyError,
        TypeError,
        ValueError
    ) as error:

        print(
            "\nGPS unavailable:",
            error
        )

        return None

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("AI SMART BUS - PERSON DETECTION")
    print("=" * 60)

    # --------------------------------------------------------
    # CHECK MODEL
    # --------------------------------------------------------

    if not MODEL_PATH.exists():

        raise SystemExit(
            f"YOLO model not found: {MODEL_PATH}"
        )

    print("\nLoading YOLO11 model...")

    model = YOLO(str(MODEL_PATH))

    person_class_id = get_person_class_id(model)

    print("YOLO model loaded.")
    print("Person class ID:", person_class_id)

    # --------------------------------------------------------
    # HTTP SESSION
    # --------------------------------------------------------

    session = requests.Session()

    # --------------------------------------------------------
    # CONNECT GPS
    # --------------------------------------------------------

    print("\nConnecting to Android GPS through FastAPI...")

    print("Backend:", BACKEND_URL)
    print("Bus ID:", BUS_ID)

    gps_data = get_live_gps(session)

    if gps_data:

        print("GPS connected!")
        print("Latitude:", gps_data["latitude"])
        print("Longitude:", gps_data["longitude"])
        print("Accuracy:", gps_data["accuracy"], "metres")

    else:

        print(
            "Waiting for fresh Android GPS readings..."
        )

    # --------------------------------------------------------
    # CONNECT MOBILE CAMERA
    # --------------------------------------------------------

    print("\nConnecting mobile IP camera...")

    print("Camera URL:", CAMERA_URL)

    cap = cv2.VideoCapture(
        CAMERA_URL,
        cv2.CAP_FFMPEG
    )

    if not cap.isOpened():

        session.close()

        raise SystemExit(
            "ERROR: Cannot connect to mobile camera. "
            "Check phone IP, camera app and Wi-Fi."
        )

    print("Mobile camera connected!")

    # --------------------------------------------------------
    # DETECTION START
    # --------------------------------------------------------

    print("\nByteTrack enabled.")
    print("Person detection started.")
    print("Press Q to stop.")

    uploaded_tracks = set()

    last_attempt = {}

    last_gps_poll = 0

    last_gps_error_message = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:

                print(
                    "Camera frame unavailable. "
                    "Check phone connection."
                )

                break

            # ------------------------------------------------
            # FRAME TIMESTAMP
            # ------------------------------------------------

            frame_timestamp = datetime.now(timezone.utc)

            timestamp_iso = frame_timestamp.isoformat()

            # ------------------------------------------------
            # REFRESH GPS PERIODICALLY
            # ------------------------------------------------

            current_time = time.monotonic()

            if current_time - last_gps_poll >= GPS_POLL_INTERVAL:

                last_gps_poll = current_time

                new_gps_data = get_live_gps(session)

                if new_gps_data is not None:

                    gps_data = new_gps_data

                else:

                    gps_data = None

                    if current_time - last_gps_error_message >= 5:

                        print(
                            "WARNING: Fresh GPS unavailable."
                        )

                        last_gps_error_message = current_time

            # ------------------------------------------------
            # GPS VALUES
            # ------------------------------------------------

            if gps_data is not None:

                latitude = gps_data["latitude"]

                longitude = gps_data["longitude"]

                gps_text = (
                    f"GPS: {latitude:.6f}, "
                    f"{longitude:.6f}"
                )

                gps_accuracy = gps_data["accuracy"]

            else:

                latitude = None

                longitude = None

                gps_accuracy = None

                gps_text = "GPS: NO FIX"

            # ------------------------------------------------
            # YOLO + BYTETRACK
            # ------------------------------------------------

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE_THRESHOLD,
                classes=[person_class_id],
                verbose=False
            )

            result = results[0]

            annotated_frame = result.plot()

            persons = []

            boxes = result.boxes

            if (
                boxes is not None
                and boxes.id is not None
            ):

                for index, box in enumerate(boxes):

                    class_id = int(box.cls[0])

                    if class_id != person_class_id:
                        continue

                    track_id = int(
                        boxes.id[index].item()
                    )

                    confidence = float(box.conf[0])

                    coordinates = [
                        round(float(value), 2)
                        for value in box.xyxy[0].tolist()
                    ]

                    persons.append({

                        "track_id": track_id,

                        "confidence": confidence,

                        "bbox": coordinates

                    })

            # ------------------------------------------------
            # DISPLAY INFORMATION
            # ------------------------------------------------

            cv2.putText(
                annotated_frame,
                f"PERSONS: {len(persons)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                gps_text,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            if gps_accuracy is not None:

                cv2.putText(
                    annotated_frame,
                    f"GPS ACCURACY: {gps_accuracy:.1f}m",
                    (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

            # ------------------------------------------------
            # PERSON INCIDENT UPLOAD
            # ------------------------------------------------

            if persons:

                if latitude is None or longitude is None:

                    cv2.putText(
                        annotated_frame,
                        "GPS UNAVAILABLE - UPLOAD DISABLED",
                        (20, 155),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2
                    )

                else:

                    for person in persons:

                        track_id = person["track_id"]

                        # Already successfully uploaded
                        if track_id in uploaded_tracks:
                            continue

                        now = time.monotonic()

                        previous_attempt = last_attempt.get(
                            track_id,
                            0
                        )

                        if (
                            now - previous_attempt
                            < TRACK_RETRY_SECONDS
                        ):
                            continue

                        last_attempt[track_id] = now

                        filename = (
                            f"person_track_{track_id}_"
                            f"{frame_timestamp.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                        )

                        evidence_path = EVIDENCE_DIR / filename

                        # Save original frame
                        if not cv2.imwrite(
                            str(evidence_path),
                            frame
                        ):

                            print(
                                "Could not save evidence:",
                                filename
                            )

                            continue

                        try:

                            # --------------------------------
                            # UPLOAD INCIDENT
                            # --------------------------------

                            with evidence_path.open("rb") as photo:

                                response = session.post(
                                    f"{BACKEND_URL}/incidents",

                                    data={

                                        "type": "person",

                                        "latitude": latitude,

                                        "longitude": longitude,

                                        "confidence": person["confidence"],

                                        "time": timestamp_iso,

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

                            incident = response.json()

                            uploaded_tracks.add(track_id)

                            print("\n" + "=" * 50)

                            print("PERSON INCIDENT UPLOADED")

                            print("Track ID:", track_id)

                            print(
                                "Confidence:",
                                round(
                                    person["confidence"] * 100,
                                    2
                                ),
                                "%"
                            )

                            print(
                                "GPS:",
                                latitude,
                                longitude
                            )

                            print(
                                "GPS Accuracy:",
                                gps_accuracy,
                                "metres"
                            )

                            print(
                                "Incident ID:",
                                incident.get("id")
                            )

                            print(
                                "Photo:",
                                incident.get("photo")
                            )

                            print("=" * 50)

                            # --------------------------------
                            # UPLOAD TRACKING METADATA
                            # --------------------------------

                            try:

                                event_response = session.post(
                                    f"{BACKEND_URL}/api/events",

                                    json={

                                        "event_type": "person_tracking",

                                        "label": "person",

                                        "confidence": person["confidence"],

                                        "latitude": latitude,

                                        "longitude": longitude,

                                        "timestamp": timestamp_iso,

                                        "metadata": {

                                            "track_id": track_id,

                                            "bus_id": BUS_ID,

                                            "incident_id": incident.get("id"),

                                            "bounding_box": person["bbox"],

                                            "tracker": "ByteTrack"

                                        }

                                    },

                                    timeout=10
                                )

                                event_response.raise_for_status()

                                print(
                                    "Tracking metadata saved."
                                )

                            except requests.RequestException as error:

                                print(
                                    "Tracking metadata upload failed:",
                                    error
                                )

                        except requests.RequestException as error:

                            print(
                                "Incident upload failed:",
                                error
                            )

                            print(
                                "Evidence retained:",
                                evidence_path
                            )

            else:

                cv2.putText(
                    annotated_frame,
                    "Scanning for people...",
                    (20, 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            # ------------------------------------------------
            # CAMERA WINDOW
            # ------------------------------------------------

            cv2.imshow(
                "AI Smart Bus - Mobile Person Detection",
                annotated_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()

        session.close()

        cv2.destroyAllWindows()

        print("\nPerson detection stopped.")

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()