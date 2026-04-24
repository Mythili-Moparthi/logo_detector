from pathlib import Path
import argparse
import yaml

from src.utils.image_utils import load_image, save_image
from src.utils.visualization import draw_bbox
from src.utils.io_utils import save_json
from src.detection.trailer_detector import TrailerDetector
from src.detection.graphic_detector import GraphicDetector


def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_directories(cfg):
    for _, path in cfg["paths"].items():
        Path(path).mkdir(parents=True, exist_ok=True)


def process_image(image_path, cfg):
    image = load_image(image_path)
    annotated = image.copy()

    trailer_detector = TrailerDetector()
    graphic_detector = GraphicDetector()

    trailer_result = trailer_detector.detect(image)

    graphic_result = {
        "detected": False,
        "bbox": None,
        "score": 0.0
    }

    if trailer_result["detected"]:
        annotated = draw_bbox(
            annotated,
            trailer_result["bbox"],
            cfg["project1"]["trailer_class"],
            color=(255, 0, 0)
        )

        graphic_result = graphic_detector.detect(image, trailer_result["bbox"])

        if graphic_result["detected"]:
            annotated = draw_bbox(
                annotated,
                graphic_result["bbox"],
                cfg["project1"]["graphic_class"],
                color=(0, 255, 0)
            )

    image_name = Path(image_path).stem
    annotated_path = Path(cfg["paths"]["annotated_output"]) / f"{image_name}_annotated.jpg"
    json_path = Path(cfg["paths"]["json_output"]) / f"{image_name}.json"

    result = {
        "image_name": Path(image_path).name,
        "project": cfg["project"]["name"],
        "project1_results": {
            "trailer_detection": trailer_result,
            "graphic_detection": graphic_result
        },
        "status": "success"
    }

    save_image(annotated, annotated_path)
    save_json(result, json_path)

    return annotated_path, json_path, result


def main():
    parser = argparse.ArgumentParser(description="Lowen Project - Phase 2 Project 1 pipeline")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_directories(cfg)

    annotated_path, json_path, result = process_image(args.image, cfg)

    print("Processing complete.")
    print(f"Annotated image saved to: {annotated_path}")
    print(f"JSON saved to: {json_path}")
    print(result)


if __name__ == "__main__":
    main()