import cv2
from detector import PersonDetector


IMAGE_PATH = "../data/test.jpg"

# Create detector
detector = PersonDetector()

# Read image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Detect people
detections = detector.detect(image)

print(f"Persons detected: {len(detections)}")

# Draw bounding boxes
for detection in detections:
    x1, y1, x2, y2 = detection["bbox"]
    confidence = detection["confidence"]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        f"Person {confidence:.2f}",
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# Show result
cv2.imshow("CrowdSense - RT-DETR Test", image)

cv2.waitKey(0)
cv2.destroyAllWindows()