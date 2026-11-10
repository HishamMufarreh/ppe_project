from ultralytics import YOLO

model = YOLO('runs/detect/ppe_first_run-2/weights/best.pt')

results = model.predict(
    source='test/images',
    save=True,
    conf=0.4,
    device='mps'
)

print("Testing completed! The resulting images are saved in runs/detect/predict/")