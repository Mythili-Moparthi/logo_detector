from pathlib import Path
import argparse
import json
import cv2
from ultralytics import YOLO


def detect_trailer_side(image):
    """
    Simple fallback trailer detector.
    Assumes the trailer occupies a large rectangular region in the middle/lower image.
    This is a placeholder until we improve trailer detection.
    """
    h, w = image.shape[:2]

    x1 = int(w * 0.08)
    y1 = int(h * 0.22)
    x2 = int(w * 0.95)
    y2 = int(h * 0.78)

    return {
        "detected": True,
        "bbox": [x1, y1, x2, y2],
        "method": "heuristic_roi"
    }


def bbox_inside(inner, outer):
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    return ix1 >= ox1 and iy1 >= oy1 and ix2 <= ox2 and iy2 <= oy2


def intersection_area(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x_left = max(ax1, bx1)
    y_top = max(ay1, by1)
    x_right = min(ax2, bx2)
    y_bottom = min(ay2, by2)

    if x_right <= x_left or y_bottom <= y_top:
        return 0

    return (x_right - x_left) * (y_bottom - y_top)


def pick_best_logo_in_trailer(detections, trailer_bbox):
    """
    Prefer detections fully inside trailer.
    If none are fully inside, choose the one with largest overlap.
    """
    inside = []
    overlapping = []

    for det in detections:
        bbox = det["bbox"]
        if bbox_inside(bbox, trailer_bbox):
            inside.append(det)
        else:
            overlap = intersection_area(bbox, trailer_bbox)
            if overlap > 0:
                det = det.copy()
                det["overlap_area"] = overlap
                overlapping.append(det)

    if inside:
        inside.sort(key=lambda d: d["confidence"], reverse=True)
        return inside[0]

    if overlapping:
        overlapping.sort(key=lambda d: (d["overlap_area"], d["confidence"]), reverse=True)
        return overlapping[0]

    return None


def draw_bbox(image, bbox, label, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--weights", required=True, help="Path to trained logo detector weights")
    args = parser.parse_args()

    image_path = Path(args.image)
    weights_path = Path(args.weights)

    output_img_dir = Path("outputs/annotated")
    output_json_dir = Path("outputs/json")
    output_img_dir.mkdir(parents=True, exist_ok=True)
    output_json_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    annotated = image.copy()

    # Step 1: Trailer detection
    trailer_result = detect_trailer_side(image)
    trailer_bbox = trailer_result["bbox"]

    annotated = draw_bbox(
        annotated,
        trailer_bbox,
        "trailer_side",
        color=(255, 0, 0),
        thickness=2
    )

    # Step 2: Logo detection
    model = YOLO(str(weights_path))
    results = model(str(image_path))

    all_logo_detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())

            all_logo_detections.append({
                "class_name": "logo_region",
                "confidence": round(conf, 4),
                "bbox": [x1, y1, x2, y2]
            })

    best_logo = pick_best_logo_in_trailer(all_logo_detections, trailer_bbox)

    if best_logo is not None:
        annotated = draw_bbox(
            annotated,
            best_logo["bbox"],
            f"logo_region {best_logo['confidence']:.2f}",
            color=(0, 255, 0),
            thickness=2
        )

    # Save outputs
    annotated_path = output_img_dir / f"{image_path.stem}_project1_stage1.jpg"
    json_path = output_json_dir / f"{image_path.stem}_project1_stage1.json"

    cv2.imwrite(str(annotated_path), annotated)

    payload = {
        "image_name": image_path.name,
        "project": "Lowen_Project",
        "project1_results": {
            "trailer_detection": trailer_result,
            "all_logo_detections": all_logo_detections,
            "selected_logo_detection": best_logo
        }
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Annotated image saved to: {annotated_path}")
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()