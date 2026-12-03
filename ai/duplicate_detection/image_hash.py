from PIL import Image
import imagehash


class ImageDuplicateChecker:
    def __init__(self, threshold=5):
        self.threshold = threshold

    def get_hash(self, image_path):
        """Generate a perceptual hash for an image."""
        try:
            with Image.open(image_path) as image:
                return str(imagehash.phash(image.convert("RGB")))
        except Exception as error:
            print(f"Image hash error: {error}")
            return None

    def compare_hashes(self, hash1, hash2):
        """Return the visual difference between two image hashes."""
        if not hash1 or not hash2:
            return None

        try:
            difference = imagehash.hex_to_hash(hash1) - imagehash.hex_to_hash(hash2)

            return {
                "duplicate": difference <= self.threshold,
                "difference": difference,
                "threshold": self.threshold
            }
        except (ValueError, TypeError):
            return None

    def is_duplicate(self, new_hash, existing_hashes):
        """Compare a new image against previously stored image hashes."""
        if not new_hash:
            return {
                "duplicate": False,
                "reason": "Image hash unavailable"
            }

        for report in existing_hashes:
            old_hash = report.get("image_hash")

            result = self.compare_hashes(new_hash, old_hash)

            if result and result["duplicate"]:
                return {
                    "duplicate": True,
                    "reason": "Similar image already exists",
                    "difference": result["difference"],
                    "existing_report_id": report.get("id")
                }

        return {
            "duplicate": False,
            "reason": "New image"
        }


if __name__ == "__main__":
    checker = ImageDuplicateChecker(threshold=5)

    print("Image duplicate checker loaded successfully.")
    print("Threshold:", checker.threshold)
