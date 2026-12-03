
# ai/gps.py

import time
import threading
from collections import deque
from datetime import datetime, timezone


class GPSManager:

    def __init__(self, max_history=300):
        self.history = deque(maxlen=max_history)
        self.lock = threading.Lock()

    def add_location(self, data):

        timestamp = data["timestamp"]

        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )

        if timestamp.tzinfo is None:
            raise ValueError("GPS timestamp must include timezone")

        reading = {
            "bus_id": data["bus_id"],
            "latitude": float(data["latitude"]),
            "longitude": float(data["longitude"]),
            "accuracy": float(data["accuracy"]),
            "timestamp": timestamp.timestamp()
        }

        if not -90 <= reading["latitude"] <= 90:
            raise ValueError("Invalid latitude")

        if not -180 <= reading["longitude"] <= 180:
            raise ValueError("Invalid longitude")

        if reading["accuracy"] < 0:
            raise ValueError("Invalid accuracy")

        with self.lock:
            self.history.append(reading)

        return reading

    def get_location(
        self,
        bus_id,
        detection_time=None,
        max_difference=2.0,
        max_accuracy=25.0
    ):

        if detection_time is None:
            detection_time = time.time()

        with self.lock:
            readings = [
                r for r in self.history
                if r["bus_id"] == bus_id
            ]

        if not readings:
            return None

        nearest = min(
            readings,
            key=lambda r: abs(r["timestamp"] - detection_time)
        )

        difference = abs(
            nearest["timestamp"] - detection_time
        )

        if difference > max_difference:
            return None

        if nearest["accuracy"] > max_accuracy:
            return None

        # Reject old GPS data
        if time.time() - nearest["timestamp"] > 15:
            return None

        return {
            **nearest,
            "time_difference": round(difference, 3)
        }


gps_manager = GPSManager()
