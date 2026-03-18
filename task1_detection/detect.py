# run inference on images/videos using trained model

import os
import sys
import argparse
import time
from pathlib import Path

def find_best_weights(base_dir):
    """Look for best.pt in common locations"""
    candidates = [
        base_dir / "models" / "uav_detector" / "weights" / "best.pt",
        base_dir / "models" / "uav_detector" / "weights" / "last.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    # Try any best.pt in models dir
    found = list(base_dir.glob("models/**/best.pt"))
    if found:
        return found[0]
    return None

def main():
    parser = argparse.ArgumentParser(description="UAV Detection - YOLOv8 Inference")
    parser.add_argument("--source", type=str, required=True,
                        help="Path to image, video, folder, or webcam index (0)")
    parser.add_argument("--weights", type=str, default="",
                        help="Path to model weights (default: auto-find best.pt)")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Confidence threshold (default: 0.35)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="IoU threshold for NMS (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size")
    parser.add_argument("--save-dir", type=str, default="",
                        help="Output directory for annotated results")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save output, just display")
    args = parser.parse_args()

    from ultralytics import YOLO
    import cv2

    base_dir = Path(__file__).resolve().parent

    # resolve weights path
    if args.weights:
        weights_path = Path(args.weights)
    else:
        weights_path = find_best_weights(base_dir)
        if weights_path is None:
            print("Error: No trained weights found. Run train.py first.")
            print("        Or pass --weights path/to/model.pt")
            sys.exit(1)

    out_dir = Path(args.save_dir) if args.save_dir else base_dir / "results" / "detections"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running inference on {args.source} using {weights_path}")

    model = YOLO(str(weights_path))

    # handle source - convert numeric string to int for webcam
    source = args.source
    if source.isdigit():
        source = int(source)

    start = time.time()

    results = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=not args.no_save,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        stream=True,
        verbose=False,
    )

    total_detections = 0
    frame_count = 0

    for result in results:
        frame_count += 1
        boxes = result.boxes
        n_det = len(boxes) if boxes is not None else 0
        total_detections += n_det

        if n_det > 0:
            print(f"  [Frame {frame_count:04d}] {n_det} UAV(s) detected:")
            for box in boxes:
                cls_id  = int(box.cls[0])
                conf    = float(box.conf[0])
                label   = result.names[cls_id]
                xyxy    = box.xyxy[0].tolist()
                print(f"    -> {label}  conf={conf:.2f}")
        else:
            # only print every 30 frames to avoid spam for video
            if frame_count % 30 == 0:
                print(f"  [Frame {frame_count:04d}] No UAV detected")

    elapsed = time.time() - start
    print(f"\n  Done. Processed {frame_count} frame(s) in {elapsed:.1f}s")
    print(f"  Total detections : {total_detections}")
    if not args.no_save:
        print(f"  Results saved to : {out_dir}")

if __name__ == "__main__":
    main()
