import sys
import os
from ultralytics import YOLO

def predict_image(image_path, weights_path='landscape_yolo.pt'):
    if not os.path.exists(image_path):
        return f"Error: Image file '{image_path}' not found."
    if not os.path.exists(weights_path):
        return f"Error: Model weights file '{weights_path}' missing."

    # Load model and run inference instantly
    model = YOLO(weights_path)
    results = model(image_path, verbose=False)
    
    # Extract prediction
    probs = results[0].probs
    predicted_idx = probs.top1
    class_name = results[0].names[predicted_idx]
    
    return class_name

if __name__ == '__main__':
    if len(sys.argv) > 1:
        img_target = sys.argv[1]
        result = predict_image(img_target)
        print(f"Inference Result: {result.upper()}")
    else:
        print("Please provide an image path. Example: python Inference.py path_to_image.jpg")
