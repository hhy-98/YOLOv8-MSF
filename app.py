from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import io

app = Flask(__name__)
CORS(app)

# 加载YOLOv8预训练模型（PyTorch）
model = YOLO("runs\\detect\\train35\\weights\\best.pt")  # 可换成 yolov8s.pt 精度更高

@app.route('/detect', methods=['POST'])
def detect():
    file = request.files['image']
    threshold = float(request.form.get('threshold', 0.5))
    img = Image.open(file.stream).convert("RGB")

    # YOLO推理
    results = model(img, conf=threshold)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    cls_ids = results.boxes.cls.cpu().numpy().astype(int)
    names = results.names

    res = []
    for b, s, cid in zip(boxes, scores, cls_ids):
        res.append({
            "box": b.tolist(),
            "score": float(s),
            "cls": names[cid]
        })
    return jsonify(res)

@app.route('/save-result', methods=['POST'])
def save_result():
    file = request.files['image']
    threshold = float(request.form.get('threshold', 0.5))
    img = Image.open(file.stream).convert("RGB")
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    results = model(img, conf=threshold)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    cls_ids = results.boxes.cls.cpu().numpy().astype(int)
    names = results.names

    for b, s, cid in zip(boxes, scores, cls_ids):
        x1, y1, x2, y2 = map(int, b)
        text = f"{names[cid]} {s:.2f}"
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_cv, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    img_byte_arr = io.BytesIO()
    cv2.imencode('.jpg', img_cv)[1].tofile(img_byte_arr)
    img_byte_arr.seek(0)
    return send_file(img_byte_arr, mimetype='image/jpeg', as_attachment=True, download_name='yolo_result.jpg')

if __name__ == '__main__':
    app.run(host="127.0.0.1", port=5000, debug=True)