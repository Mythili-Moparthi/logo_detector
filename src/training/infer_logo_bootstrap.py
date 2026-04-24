from pathlib import Path
import argparse
import json
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--weights", required=True, help="Path to trained weights")
    args = parser.parse_args()

    image_path = Path(args.image)
    weights_path = Path(args.weights)

    output_img_dir = Path("outputs/annotated")
    output_json_dir = Path("outputs/json")
    output_img_dir.mkdir(parents=True, exist_ok=True)
    output_json_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    results = model(str(image_path))

    image = cv2.imread(str(image_path))
    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())

            detections.append({
                "class_name": "logo_region",
                "confidence": round(conf, 4),
                "bbox": [x1, y1, x2, y2]
            })

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image,
                f"logo_region {conf:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    annotated_path = output_img_dir / f"{image_path.stem}_logo_detected.jpg"
    json_path = output_json_dir / f"{image_path.stem}_logo_detected.json"

    cv2.imwrite(str(annotated_path), image)

    payload = {
        "image_name": image_path.name,
        "model_weights": str(weights_path),
        "detections": detections
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Annotated image saved to: {annotated_path}")
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()