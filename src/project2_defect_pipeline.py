from pathlib import Path
import argparse
import json
import cv2
import numpy as np


def draw_bbox(image, bbox, label, color=(0, 0, 255), thickness=2):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )
    return image


def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    return enhanced


def get_foreground_mask(preprocessed):
    binary = cv2.adaptiveThreshold(
        preprocessed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return binary


def detect_candidate_components(mask, image_shape):
    h, w = image_shape[:2]
    img_area = h * w

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates = []

    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        area_ratio = area / img_area
        aspect_ratio = bw / max(bh, 1)

        if area < 20:
            continue
        if area_ratio > 0.20:
            continue

        suspicious_score = 0

        if area < 200:
            suspicious_score += 1.0

        if aspect_ratio < 0.25 or aspect_ratio > 8:
            suspicious_score += 1.0

        if bh < 10 or bw < 5:
            suspicious_score += 1.0

        candidates.append({
            "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
            "area": int(area),
            "aspect_ratio": round(float(aspect_ratio), 3),
            "score": round(float(suspicious_score), 3)
        })

    return candidates


def detect_irregular_regions(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    irregulars = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 30:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)
        extent = area / max(w * h, 1)

        score = 0
        if extent < 0.25:
            score += 1.0
        if circularity < 0.15:
            score += 1.0
        if w < 8 or h < 8:
            score += 0.5

        if score >= 1.0:
            irregulars.append({
                "bbox": [int(x), int(y), int(x + w), int(y + h)],
                "area": round(float(area), 2),
                "extent": round(float(extent), 3),
                "circularity": round(float(circularity), 3),
                "score": round(float(score), 3)
            })

    return irregulars


def merge_boxes(boxes, iou_threshold=0.2):
    if not boxes:
        return []

    def iou(box1, box2):
        x11, y11, x12, y12 = box1
        x21, y21, x22, y22 = box2

        xi1 = max(x11, x21)
        yi1 = max(y11, y21)
        xi2 = min(x12, x22)
        yi2 = min(y12, y22)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        inter = (xi2 - xi1) * (yi2 - yi1)
        a1 = (x12 - x11) * (y12 - y11)
        a2 = (x22 - x21) * (y22 - y21)
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    merged = []
    used = [False] * len(boxes)

    for i in range(len(boxes)):
        if used[i]:
            continue

        x1, y1, x2, y2 = boxes[i]
        used[i] = True

        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue
            if iou([x1, y1, x2, y2], boxes[j]) > iou_threshold:
                bx1, by1, bx2, by2 = boxes[j]
                x1 = min(x1, bx1)
                y1 = min(y1, by1)
                x2 = max(x2, bx2)
                y2 = max(y2, by2)
                used[j] = True

        merged.append([x1, y1, x2, y2])

    return merged


def filter_final_boxes(boxes):
    final = []
    for box in boxes:
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        area = w * h

        if area < 50:
            continue
        final.append(box)
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    args = parser.parse_args()

    image_path = Path(args.image)

    output_img_dir = Path("outputs/annotated")
    output_json_dir = Path("outputs/json")
    output_img_dir.mkdir(parents=True, exist_ok=True)
    output_json_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    annotated = image.copy()

    preprocessed = preprocess_image(image)
    mask = get_foreground_mask(preprocessed)

    comp_candidates = detect_candidate_components(mask, image.shape)
    contour_candidates = detect_irregular_regions(mask)

    raw_boxes = [c["bbox"] for c in comp_candidates if c["score"] >= 1.0]
    raw_boxes += [c["bbox"] for c in contour_candidates if c["score"] >= 1.0]

    merged_boxes = merge_boxes(raw_boxes, iou_threshold=0.15)
    final_boxes = filter_final_boxes(merged_boxes)

    detections = []
    for idx, box in enumerate(final_boxes, start=1):
        detections.append({
            "id": idx,
            "label": "weed_defect",
            "bbox": box
        })
        annotated = draw_bbox(annotated, box, f"weed_defect_{idx}")

    annotated_path = output_img_dir / f"{image_path.stem}_project2_defects.jpg"
    json_path = output_json_dir / f"{image_path.stem}_project2_defects.json"
    mask_path = output_img_dir / f"{image_path.stem}_project2_mask.jpg"

    cv2.imwrite(str(annotated_path), annotated)
    cv2.imwrite(str(mask_path), mask)

    payload = {
        "image_name": image_path.name,
        "project": "Lowen_Project",
        "project2_results": {
            "num_defects_detected": len(detections),
            "detections": detections
        },
        "notes": {
            "approach": "rule_based_cv",
            "description": "Adaptive thresholding + connected components + contour irregularity analysis"
        }
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Annotated image saved to: {annotated_path}")
    print(f"Mask image saved to: {mask_path}")
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()