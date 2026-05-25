import os
import io
from flask import Flask, request, jsonify, render_template  # render_template zaroori hai
from ultralytics import YOLO
from PIL import Image

app = Flask(__name__)
WEIGHTS_PATH = 'landscape_yolo.pt'

if os.path.exists(WEIGHTS_PATH):
    model = YOLO(WEIGHTS_PATH)
    print(f"Flask loaded YOLO weights successfully from {WEIGHTS_PATH}")
else:
    model = YOLO('yolov8n-cls.pt')
    print(f"Warning: {WEIGHTS_PATH} not found. Running with baseline model.")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part found in the request parameters'}), 400

    uploaded_file = request.files['file']
    if uploaded_file.filename == '':
        return jsonify({'error': 'No file selected for upload'}), 400

    try:
        img_bytes = uploaded_file.read()
        raw_image = Image.open(io.BytesIO(img_bytes)).convert('RGB')

        results = model(raw_image, verbose=False)
        probs = results[0].probs
        predicted_idx = probs.top1
        prediction = results[0].names[predicted_idx]

        return jsonify({
            'status': 'success',
            'prediction': prediction.upper()
        })

    except Exception as e:
        return jsonify({'error': f"Failed to parse or process image: {str(e)}"}), 500

@app.route('/', methods=['GET'])
def index():
    # Yeh aapke templates/index.html ko screen par dikhayega
    return render_template('index.html')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)