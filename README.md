# Lowen_Project

Computer vision pipeline for:

- Project 1: Trailer Graphics Detection & Measurement
- Project 2: Weeding Defect Detection in Cut Graphics

## Structure
- `src/detection/` → detection modules
- `src/measurement/` → calibration and measurement logic
- `src/classification/` → classification logic
- `src/utils/` → helper utilities
- `outputs/annotated/` → output images
- `outputs/json/` → machine-readable outputs

## Setup
```bash
python -m venv lenv
lenv\Scripts\activate
pip install -r requirements.txt
python src/main.py


## Model (Hugging Face)

The trained model is hosted here:

https://huggingface.co/MythiliMoparthi/logo-detector

The model is loaded during runtime, so no need to download it manually.



##Project1 -Run Command

python src/project1_full_pipeline.py --image data/raw/Image 1.png --weights https://huggingface.co/MythiliMoparthi/logo-detector/resolve/main/best.pt

##Project2 - Run Command

python src/project2_defect_pipeline.py --image data/raw/Image 3.png

##Using the Model Directly

You can also use the model independently like this:

from ultralytics import YOLO

model = YOLO("https://huggingface.co/MythiliMoparthi/logo-detector/resolve/main/best.pt")

results = model("data/raw/Image 1.png")

print(results)