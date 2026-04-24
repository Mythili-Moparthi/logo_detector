from pathlib import Path
from ultralytics import YOLO


def main():
    project_root = Path(__file__).resolve().parents[2]
    #data_yaml = project_root / "data" / "processed" / "logo_bootstrap" / "data.yaml"
    data_yaml = project_root / "data" / "processed" / "logo_bootstrap_subset" / "data.yaml"

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(data_yaml),
        epochs=5,
        imgsz=640,
        batch=8,
        workers=0,
        project=str(project_root / "models"),
        name="logo_bootstrap",
        exist_ok=True
    )

    print("Training complete.")
    print("Best weights should be under models/logo_bootstrap/weights/best.pt")


if __name__ == "__main__":
    main()