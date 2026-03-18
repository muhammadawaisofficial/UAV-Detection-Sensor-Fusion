# UAV Object Detection System

UAV detection and sensor fusion project.

Contains two parts:
- **Task 1**: YOLOv8 model for detecting Quadcopters, Fixed-wing UAVs, and FPV Drones.
- **Task 2**: Sensor fusion script (radar, optical, acoustic) to decide if a drone is there.

---

## Setup

### Install dependencies

```bash
pip install -r requirements.txt
```

> Requires Python 3.8+ and CUDA (optional - CPU works but training is slower).

---

## Task 1 - UAV Object Detection

### Step 1: Download the dataset

```bash
cd task1_detection
python download_dataset.py
```

This downloads a YOLO-format UAV dataset from Roboflow (classes: Quadcopter, Fixed-wing UAV, FPV Drone).

### Step 2: Train the model

```bash
python train.py
```

Optional flags:
```bash
python train.py --epochs 80 --batch 8 --device 0   # GPU training
python train.py --epochs 30 --batch 4 --device cpu  # CPU-only
```

Training results and plots are saved in `models/uav_detector/`.

### Step 3: Run inference

Single image:
```bash
python detect.py --source results/test_images/drone1.jpg
```

Folder of images:
```bash
python detect.py --source results/test_images/
```

Video file:
```bash
python detect.py --source results/test_video.mp4
```

Webcam:
```bash
python detect.py --source 0
```

Outputs are saved to `results/detections/`.

## Task 2 - Multi-Sensor Fusion

### Run all test scenarios

```bash
cd task2_fusion
python demo.py
```

This runs 6 predefined scenarios (varying lighting, weather, noise conditions) and prints color-coded results to the terminal.

### Run a custom sensor reading

```bash
python demo.py --radar 0.81 --optical 0.76 --acoustic 0.45
```

### Run interactively

```bash
python demo.py --interactive
```

### Run a single specific scenario

```bash
python demo.py --scenario 3   # night flight scenario
```

Results are logged to `task2_fusion/results/fusion_log.txt`.

---

## Fusion Logic

| Sensor | Weight | Notes |
|---|---|---|
| Radar | 0.40 | Most reliable |
| Optical | 0.35 | Good in daylight |
| Acoustic | 0.25 | Pretty noisy |

Decision thresholds:
- Fused score ≥ 0.60 → **Drone Present**
- Fused score ≤ 0.35 → **No Drone**
- Between thresholds → **Uncertain**

Missing sensors are handled automatically - their weight is redistributed to remaining active sensors.

---

## Notes

- The model was fine-tuned from `yolov8n.pt` (pretrained on COCO). Using a larger variant like `yolov8s.pt` or `yolov8m.pt` in `train.py` will generally give better accuracy at the cost of speed.
- The fusion weights and thresholds are easily adjustable as arguments in `demo.py`.
- See `technical_note/technical_note.md` for full design rationale, assumptions, and limitations.
