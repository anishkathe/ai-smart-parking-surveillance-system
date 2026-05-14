# train_indian_plates.py

from roboflow import Roboflow
from ultralytics import YOLO
import os, shutil

def main():
    # --- 0. Clean previous training runs ---
    if os.path.exists("runs"):
        shutil.rmtree("runs")
        print("[INFO] Old 'runs/' directory deleted.")

    # --- 1. Download dataset from Roboflow ---
    rf = Roboflow(api_key="gBQDqKmM5qNTewR3iT5U")  # your API key
    project = rf.workspace("anish-8oucf").project("license-plate-recognition-rxg4e-1bihm")
    version = project.version(1)
    dataset = version.download("yolov8")

    print("[INFO] Dataset downloaded at:", dataset.location)

    # --- 2. Load YOLOv8n (nano model) ---
    model = YOLO("yolov8n.pt")

    # --- 3. Train ---
    results = model.train(
        data=os.path.join(dataset.location, "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=16,
        workers=0,   # Windows fix: avoids multiprocessing crash
        project="runs",  # Always save here
        name="train"     # Folder name fixed as runs/train
    )

    # --- 4. Save best weights ---
    weights_src = "runs/train/weights/best.pt"
    weights_dst = "best.pt"

    if os.path.exists(weights_src):
        shutil.copy(weights_src, weights_dst)
        print(f"[INFO] Training complete! Weights saved as {weights_dst}")
    else:
        print("[ERROR] best.pt not found. Check runs/train/weights/")

if __name__ == "__main__":
    main()
