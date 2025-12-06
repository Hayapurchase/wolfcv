import kagglehub
import shutil
import os
from ultralytics import YOLO
import cv2
import numpy as np

def run_verification():
    print("1. Downloading Dataset...")
    try:
        dataset_path = kagglehub.dataset_download("ohadvolk/wolves-vs-dogs-60-20-20")
        print(f"Dataset downloaded to: {dataset_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return

    base_dir = 'datasets/wolves_dogs'
    if not os.path.exists(base_dir):
        print(f"Copying data to {base_dir}...")
        try:
            shutil.copytree(dataset_path, base_dir)
        except Exception as e:
            print(f"Copy warning: {e}")

    # Handle Nested Folder
    nested = os.path.join(base_dir, "Wolves_vs_Dogs_60_20_20_split")
    if os.path.exists(nested):
        base_dir = nested
        print(f"Adjusted base_dir to: {base_dir}")

    # Handle Case Sensitivity (Train -> train)
    # YOLO expects 'train' and 'val'
    for old_name, new_name in [('Train', 'train'), ('Valid', 'val'), ('Test', 'test')]:
        old_path = os.path.join(base_dir, old_name)
        new_path = os.path.join(base_dir, new_name)
        if os.path.exists(old_path) and not os.path.exists(new_path):
            print(f"Renaming {old_name} to {new_name}...")
            os.rename(old_path, new_path)

    print("2. Initializing YOLOv8n-cls...")
    model = YOLO('yolov8n-cls.pt')

    print("3. Starting Training (Smoke Test - 1 Epoch)...")
    try:
        if not os.path.exists(os.path.join(base_dir, 'train')):
             print("Train folder not found, skipping training.")
        else:
            model.train(
                data=base_dir, 
                epochs=1, 
                imgsz=64, 
                batch=8,
                project='wolf_verification',
                name='smoke_test',
                augment=True,
                hsv_v=0.4
            )
            print("Training smoke test complete.")
    except Exception as e:
        print(f"Training failed: {e}")

    print("4. Running Inference & Night Simulation Test...")
    try:
        # Find a wolf image (val/Wolf or val/wolf)
        # Check for capitalized 'Wolf' in dataset
        val_wolf_dir = os.path.join(base_dir, 'val', 'Wolf')
        if not os.path.exists(val_wolf_dir):
            val_wolf_dir = os.path.join(base_dir, 'val', 'wolf')
        
        if os.path.exists(val_wolf_dir):
            images = os.listdir(val_wolf_dir)
            if images:
                test_img_path = os.path.join(val_wolf_dir, images[0])
                print(f"Testing on {test_img_path}")
                
                img = cv2.imread(test_img_path)
                if img is not None:
                    img_night = (img * 0.2).astype(np.uint8)
                    cv2.imwrite('verification_night_wolf.jpg', img_night)
                    print("Created verification_night_wolf.jpg")
                    
                    results = model(img_night)
                    top_class = results[0].names[results[0].probs.top1]
                    conf = results[0].probs.top1conf.item()
                    print(f"Night Vision Prediction: {top_class} ({conf:.2f})")
                else:
                    print("Failed to load test image.")
            else:
                print("No images found in validation folder.")
        else:
            print("Validation folder (Wolf) not found.")
    except Exception as e:
        print(f"Inference failed: {e}")

if __name__ == "__main__":
    run_verification()
