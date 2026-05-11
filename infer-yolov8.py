import numpy as np
import cv2
import random
import string
from pathlib import Path
from tqdm import tqdm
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

conf = {
    'A': 0.1,
    'AA': 0.08,
    'AAA': 0.07,
    'AB': 0.06,
    'C': 0.06,
    'PB-I': 0.07,
    'PB-II': 0.05,
    'BITS': 0.05,
    'BULK': 0.05,
}

model = YOLO('runs/detect/train/weights/best.pt')
ds_path = Path('datasets/CBD')
samp_path = Path('data/BULKS.jpg')

for img_dir in tqdm(ds_path.iterdir(), desc='CBD Rank', position=0, total=9):
    for img in tqdm(img_dir.iterdir(), desc='Image', position=1, leave=False):
        if img.is_file():
            results = model(
                    img,
                    imgsz=2912,
                    iou=0.4,
                    conf=conf[img_dir.stem.upper()],
                    verbose=False
                )
        else:
            continue

        for r in results:
            boxes = r.boxes.xyxy

        image = cv2.imread(str(img))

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

            out_dir = Path(f'results/0_CBD/{img_dir.stem}')
            out_dir.mkdir(parents=True, exist_ok=True)
            name = ''.join(random.choices(string.ascii_letters + string.digits, k=8))
            out_path = out_dir / f'{name}.png'
            cv2.imwrite(str(out_path), crop)