from ai.gps import GPS
from ai.duplicate_check import DuplicateChecker
from ai.image_hash import ImageDuplicateChecker
from ai.detection_report import DetectionReport


class DetectionPipeline:

    def __init__(self):
        self.gps = GPS(mode="mock")

        self.location_checker = DuplicateChecker(
            radius_meters=15
        )

        self.image_checker = ImageDuplicateChecker(
            threshold=5
        )

        self.report_generator = DetectionReport()

        # Temporary local storage.
        # Later, connect this to Supabase.
        self.existing_reports = []

    def process_detection(self, image_path, confidence=0.90):

        # Step 1: Read GPS
        location = self.gps.read()

        if not location:
            return {
                "success": False,
                "reason": "GPS location unavailable"
            }

        # Step 2: Generate image hash
        new_hash = self.image_checker.get_hash(image_path)

        if not new_hash:
            return {
                "success": False,
                "reason": "Unable to process image"
            }

        # Step 3: Check location duplicates
        location_result = self.location_checker.is_duplicate(
            location,
            self.existing_reports
        )

        if location_result["duplicate"]:
            return {
                "success": False,
                "duplicate": True,
                "reason": location_result["reason"],
                "existing_report_id":
                    location_result.get("existing_report_id")
            }

        # Step 4: Check image duplicates
        image_result = self.image_checker.is_duplicate(
            new_hash,
            self.existing_reports
        )

        if image_result["duplicate"]:
            return {
                "success": False,
                "duplicate": True,
                "reason": image_result["reason"],
                "existing_report_id":
                    image_result.get("existing_report_id")
            }

        # Step 5: Generate report
        report = self.report_generator.create_report(
            latitude=location["latitude"],
            longitude=location["longitude"],
            image_path=image_path,
            confidence=confidence,
            detection_type="Garbage",
            image_hash=new_hash
        )

        # Step 6: Store locally for duplicate checking
        self.existing_reports.append(report)

        return {
            "success": True,
            "duplicate": False,
            "reason": "New garbage report created",
            "report": report
        }

    def close(self):
        self.gps.close()


if __name__ == "__main__":

    pipeline = DetectionPipeline()

    print("AI Detection Pipeline initialized successfully.")
    print("GPS: Ready")
    print("Location duplicate checker: Ready")
    print("Image duplicate checker: Ready")
    print("Detection report generator: Ready")

    pipeline.close()
