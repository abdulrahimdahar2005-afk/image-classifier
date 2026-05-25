import os
from ultralytics import YOLO

def train_model():
    train_dir = '/content/local_dataset'
    
    if not os.path.exists(os.path.join(train_dir, 'train')):
        print(f"Error: Training directory not found at {train_dir}/train")
        return

    print("🚀 Loading pretrained YOLO model...")
    model = YOLO('yolov8n-cls.pt')

    print("🔥 Starting YOLO model training script...")
    model.train(
        data=train_dir,
        epochs=3,
        imgsz=150,
        batch=64,
        device='cuda'
    )
    
    # Save the output weights directly to our deployment target filename
    import shutil
    shutil.copy('runs/classify/train/weights/best.pt', 'landscape_yolo.pt')
    print("🎯 Model training complete. Saved weights to 'landscape_yolo.pt'")

if __name__ == '__main__':
    train_model()
