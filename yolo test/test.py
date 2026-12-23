
from ultralytics import YOLO
import cv2
import os

# 1. Load your trained model
print("Loading CrackScan model...")

model = YOLO("best.pt")

print("Model loaded successfully!")
print("Classes:", model.names)


# 2. Load test image
image_path = "image.png"

if not os.path.exists(image_path):
    print("Error: Test image not found!")
    exit()

# 3. Run prediction
print("\nDetecting road damage...")

results = model.predict(
    source=image_path,
    conf=0.25,
    save=True
)

# 4. Display predictions
for result in results:

    print("\nDetection Results:")

    if len(result.boxes) == 0:
        print("No road damage detected.")

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(
            f"Damage: {class_name} | "
            f"Confidence: {confidence:.2%}"
        )

    # 5. Display image with bounding boxes
    annotated_image = result.plot()

    cv2.imshow(
        "CrackScan - Road Damage Detection",
        annotated_image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("\nTesting completed!")
