import math


class DuplicateChecker:
    def __init__(self, radius_meters=15):
        self.radius_meters = radius_meters

        # Reports with these statuses do not block new reports.
        self.ignored_statuses = {
            "RESOLVED",
            "COMPLETED",
            "CANCELLED",
            "DELETED"
        }

    @staticmethod
    def calculate_distance(lat1, lon1, lat2, lon2):
        """Calculate distance between two GPS coordinates in metres."""

        earth_radius = 6371000

        lat1 = math.radians(lat1)
        lon1 = math.radians(lon1)
        lat2 = math.radians(lat2)
        lon2 = math.radians(lon2)

        delta_lat = lat2 - lat1
        delta_lon = lon2 - lon1

        a = (
            math.sin(delta_lat / 2) ** 2
            + math.cos(lat1)
            * math.cos(lat2)
            * math.sin(delta_lon / 2) ** 2
        )

        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        return earth_radius * c

    def is_duplicate(self, new_location, existing_reports):
        """
        Check whether a new garbage detection is near an active report.

        new_location:
            {"latitude": ..., "longitude": ...}

        existing_reports:
            List of reports containing latitude, longitude and status.
        """

        if not new_location:
            return {
                "duplicate": False,
                "reason": "GPS location unavailable"
            }

        latitude = new_location.get("latitude")
        longitude = new_location.get("longitude")

        if latitude is None or longitude is None:
            return {
                "duplicate": False,
                "reason": "Invalid GPS coordinates"
            }

        for report in existing_reports:
            if report.get("status", "NEW").upper() in self.ignored_statuses:
                continue

            old_latitude = report.get("latitude")
            old_longitude = report.get("longitude")

            if old_latitude is None or old_longitude is None:
                continue

            distance = self.calculate_distance(
                latitude,
                longitude,
                float(old_latitude),
                float(old_longitude)
            )

            if distance <= self.radius_meters:
                return {
                    "duplicate": True,
                    "reason": "Garbage already reported nearby",
                    "distance_meters": round(distance, 2),
                    "existing_report_id": report.get("id")
                }

        return {
            "duplicate": False,
            "reason": "New garbage location"
        }


if __name__ == "__main__":
    checker = DuplicateChecker(radius_meters=15)

    existing_reports = [
        {
            "id": "REPORT-001",
            "latitude": 23.8315,
            "longitude": 91.2868,
            "status": "NEW"
        }
    ]

    # Test a location very close to the existing report.
    test_location = {
        "latitude": 23.83151,
        "longitude": 91.28681
    }

    result = checker.is_duplicate(
        test_location,
        existing_reports
    )

    print("Duplicate check:", result)
