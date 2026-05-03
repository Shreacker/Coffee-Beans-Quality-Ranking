import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO

'''
model = YOLO('checkpoints/YOLOv8/yolov8m.pt')

train_results = model.train(
    data='coco8.yaml',
    epochs=100,
    imgsz=640,
    device='cpu',
)

metrics = model.val()

path = model.export(format='onnx')
'''

model = YOLO('runs/detect/train/weights/best.pt')
samp_path = Path('data/212.jpg')

results = model(
        samp_path,
        imgsz=2912,
        iou=0.4,
        conf=0.1,
    )

for r in results:
    boxes = r.boxes.xyxy

image = cv2.imread(str(samp_path))

for i, box in enumerate(boxes):
    x1, y1, x2, y2 = map(int, box)

    if (x2 - x1) < 50 or (y2 - y1) < 50:
        continue

    pad = 5
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(image.shape[1], x2 + pad)
    y2 = min(image.shape[0], y2 + pad)

    crop = image[y1:y2, x1:x2]

    out_dir = Path('results') / samp_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'bean_{i}.png'
    cv2.imwrite(str(out_path), crop)