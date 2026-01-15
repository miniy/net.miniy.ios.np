# Japanese License Plate Detection Model Training
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(data='dataset_v4/dataset.yaml', epochs=50, imgsz=640, batch=16)
