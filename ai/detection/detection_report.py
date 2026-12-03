from datetime import datetime, timezone
import uuid


class DetectionReport:

    def __init__(self):
        pass

    def create_report(
        self,
        latitude,
        longitude,
        image_path=None,
        confidence=0.0,
        detection_type="Garbage",
        image_hash=None,
        bus_id="BUS-001",
        track_id=None,
        gps_accuracy=None,
        timestamp=None
    ):

        if timestamp is None:
            timestamp = datetime.now(timezone.utc).timestamp()

        if isinstance(timestamp, (int, float)):
            created_at = datetime.fromtimestamp(
                timestamp,
                timezone.utc
            ).isoformat()
        else:
            created_at = str(timestamp)

        report = {
            "id": f"REPORT-{uuid.uuid4().hex[:8].upper()}",
            "detection_type": str(detection_type).lower(),
            "bus_id": bus_id,
            "track_id": str(track_id) if track_id is not None else None,
            "latitude": float(latitude),
            "longitude": float(longitude),
            "confidence": round(float(confidence), 4),
            "gps_accuracy": gps_accuracy,
            "image_path": image_path,
            "image_hash": image_hash,
            "status": "PENDING",
            "created_at": created_at
        }

        return report


if __name__ == "__main__":

    detector = DetectionReport()

    report = detector.create_report(
        latitude=23.831273,
        longitude=91.287034,
        image_path="test.jpg",
        confidence=0.95,
        detection_type="Person",
        bus_id="BUS-001",
        track_id=1,
        gps_accuracy=8.0
    )

    print("Detection report created successfully:")
    print(report)
