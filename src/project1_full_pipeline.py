from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from ultralytics import YOLO

# Update this later if Lowen confirms the real standard length
KNOWN_REFERENCE_LENGTH_IN = 12.0
MIN_LOGO_CONF = 0.20


def draw_bbox(image, bbox, label, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2
    )
    return image


def detect_trailer_side(image):
    """
    Heuristic trailer ROI for now.
    Replace later with stronger detector if needed.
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


def run_logo_detection(model, image_path):
    results = model(str(image_path))
    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            conf = float(box.conf[0].item())
            if conf < MIN_LOGO_CONF:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "class_name": "logo_region",
                "confidence": round(conf, 4),
                "bbox": [x1, y1, x2, y2]
            })

    return detections


def pick_best_logo_in_trailer(detections, trailer_bbox):
    inside = []
    overlapping = []

    for det in detections:
        bbox = det["bbox"]
        if bbox_inside(bbox, trailer_bbox):
            inside.append(det)
        else:
            overlap = intersection_area(bbox, trailer_bbox)
            if overlap > 0:
                det2 = det.copy()
                det2["overlap_area"] = overlap
                overlapping.append(det2)

    if inside:
        inside.sort(key=lambda d: d["confidence"], reverse=True)
        return inside[0]

    if overlapping:
        overlapping.sort(key=lambda d: (d["overlap_area"], d["confidence"]), reverse=True)
        return overlapping[0]

    return None


def detect_reference_marker(image, trailer_bbox):
    """
    Detect red/white dashed reference-like marker using red HSV segmentation.
    """
    x1, y1, x2, y2 = trailer_bbox
    roi = image[y1:y2, x1:x2].copy()

    if roi.size == 0:
        return {"detected": False, "bbox": None, "pixel_length": None, "method": "hsv_red_contours"}

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    red_mask = cv2.dilate(red_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = -1
    roi_h, roi_w = roi.shape[:2]

    for cnt in contours:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        area = rw * rh
        if area < 150:
            continue

        aspect = rw / max(rh, 1)

        score = 0
        if aspect > 3:
            score += 3
        score += min(rw / max(roi_w, 1), 1.0) * 3
        if ry > roi_h * 0.45:
            score += 1.5

        if score > best_score:
            best_score = score
            best = [x1 + rx, y1 + ry, x1 + rx + rw, y1 + ry + rh]

    if best is None:
        return {"detected": False, "bbox": None, "pixel_length": None, "method": "hsv_red_contours"}

    bx1, by1, bx2, by2 = best
    return {
        "detected": True,
        "bbox": best,
        "pixel_length": float(bx2 - bx1),
        "method": "hsv_red_contours"
    }


def estimate_scale(reference_result):
    if not reference_result["detected"] or not reference_result["pixel_length"]:
        return None

    px_len = reference_result["pixel_length"]
    if px_len <= 0:
        return None

    inches_per_pixel = KNOWN_REFERENCE_LENGTH_IN / px_len
    return {
        "known_reference_length_in": KNOWN_REFERENCE_LENGTH_IN,
        "reference_pixel_length": round(px_len, 2),
        "inches_per_pixel": round(inches_per_pixel, 6)
    }


def compute_measurements(trailer_bbox, logo_bbox, scale_info):
    if scale_info is None:
        return {
            "trailer_length_estimated_in": None,
            "trailer_height_estimated_in": None,
            "trailer_area_estimated_sq_in": None,
            "graphic_width_estimated_in": None,
            "graphic_height_estimated_in": None,
            "graphic_area_estimated_sq_in": None
        }

    ipp = scale_info["inches_per_pixel"]

    tx1, ty1, tx2, ty2 = trailer_bbox
    gx1, gy1, gx2, gy2 = logo_bbox

    trailer_w_px = tx2 - tx1
    trailer_h_px = ty2 - ty1
    logo_w_px = gx2 - gx1
    logo_h_px = gy2 - gy1

    trailer_w_in = trailer_w_px * ipp
    trailer_h_in = trailer_h_px * ipp
    logo_w_in = logo_w_px * ipp
    logo_h_in = logo_h_px * ipp

    return {
        "trailer_length_estimated_in": round(trailer_w_in, 2),
        "trailer_height_estimated_in": round(trailer_h_in, 2),
        "trailer_area_estimated_sq_in": round(trailer_w_in * trailer_h_in, 2),
        "graphic_width_estimated_in": round(logo_w_in, 2),
        "graphic_height_estimated_in": round(logo_h_in, 2),
        "graphic_area_estimated_sq_in": round(logo_w_in * logo_h_in, 2)
    }


def classify_single_vs_set(image, logo_bbox):
    x1, y1, x2, y2 = logo_bbox
    crop = image[y1:y2, x1:x2].copy()

    if crop.size == 0:
        return {
            "label": "unknown",
            "component_count": 0,
            "method": "connected_components"
        }

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)

    component_count = 0
    crop_area = crop.shape[0] * crop.shape[1]

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > max(30, crop_area * 0.002):
            component_count += 1

    label = "single_item" if component_count <= 3 else "set"

    return {
        "label": label,
        "component_count": int(component_count),
        "method": "connected_components"
    }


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

    trailer_result = detect_trailer_side(image)
    trailer_bbox = trailer_result["bbox"]
    annotated = draw_bbox(annotated, trailer_bbox, "trailer_side", color=(255, 0, 0))

    model = YOLO(str(weights_path))
    all_logo_detections = run_logo_detection(model, image_path)
    best_logo = pick_best_logo_in_trailer(all_logo_detections, trailer_bbox)

    reference_result = detect_reference_marker(image, trailer_bbox)
    if reference_result["detected"]:
        annotated = draw_bbox(
            annotated,
            reference_result["bbox"],
            f"reference_marker {reference_result['pixel_length']:.0f}px",
            color=(0, 0, 255)
        )

    scale_info = None
    measurements = {
        "trailer_length_estimated_in": None,
        "trailer_height_estimated_in": None,
        "trailer_area_estimated_sq_in": None,
        "graphic_width_estimated_in": None,
        "graphic_height_estimated_in": None,
        "graphic_area_estimated_sq_in": None
    }
    graphic_type = {"label": "unknown", "component_count": 0, "method": "connected_components"}

    if best_logo is not None:
        annotated = draw_bbox(
            annotated,
            best_logo["bbox"],
            f"logo_region {best_logo['confidence']:.2f}",
            color=(0, 255, 0)
        )

        scale_info = estimate_scale(reference_result)
        measurements = compute_measurements(trailer_bbox, best_logo["bbox"], scale_info)
        graphic_type = classify_single_vs_set(image, best_logo["bbox"])

        x1, y1, _, _ = best_logo["bbox"]
        cv2.putText(
            annotated,
            f"type: {graphic_type['label']}",
            (x1, y1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

    annotated_path = output_img_dir / f"{image_path.stem}_project1_full.jpg"
    json_path = output_json_dir / f"{image_path.stem}_project1_full.json"

    cv2.imwrite(str(annotated_path), annotated)

    payload = {
        "image_name": image_path.name,
        "project": "Lowen_Project",
        "project1_results": {
            "trailer_detection": trailer_result,
            "all_logo_detections": all_logo_detections,
            "selected_logo_detection": best_logo,
            "reference_marker_detection": reference_result,
            "scale_estimation": scale_info,
            "measurements": measurements,
            "graphic_type": graphic_type
        },
        "assumptions": {
            "known_reference_length_in": KNOWN_REFERENCE_LENGTH_IN,
            "note": "Update this once the actual standard reference length is confirmed."
        }
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Annotated image saved to: {annotated_path}")
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()