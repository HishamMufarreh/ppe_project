"""
Raw detection on a folder of images (bounding boxes only, no access decision).
For the full gate check with compliance rules use gearscan.py.

Usage: python predict.py [--source dataset_v2/test/images] [--weights ...]
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='runs/detect/gearscan_v2/weights/best.pt')
    p.add_argument('--source', default='dataset_v2/test/images')
    p.add_argument('--device', default='mps')
    p.add_argument('--conf', type=float, default=0.4)
    args = p.parse_args()

    model = YOLO(args.weights)
    results = model.predict(source=args.source, save=True, conf=args.conf, iou=0.7,
                            device=args.device, name='predict', exist_ok=True)
    print(f'Done - {len(results)} annotated images saved in runs/detect/predict/')


if __name__ == '__main__':
    main()
