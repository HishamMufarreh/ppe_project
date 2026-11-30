import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='Train GearScan YOLOv8n on the PPE dataset')
    parser.add_argument('--data', default='data_v2.yaml', help='dataset yaml (leak-free split)')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--device', default='mps', help="'mps' (Apple Silicon), 'cpu' or CUDA index")
    parser.add_argument('--name', default='gearscan_v2', help='output folder under runs/detect/')
    args = parser.parse_args()

    # COCO-pretrained YOLOv8 Nano weights (transfer learning)
    model = YOLO('yolov8n.pt')

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=640,
        batch=16,
        device=args.device,
        workers=2,
        seed=0,
        name=args.name,
        exist_ok=True,        # always write to the same folder (no -2, -3 suffixes)
    )


if __name__ == '__main__':
    main()
