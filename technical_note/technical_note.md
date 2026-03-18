# Tech Notes

**By:** Muhammad Awais  
**Date:** March 2026  

---

## Overview

There are two main parts:
- **Task 1:** YOLOv8 vision pipeline for detecting UAVs.
- **Task 2:** Sensor fusion logic (radar/camera/mic) to make a final call on drone presence.

Everything runs locally as python scripts.

---

## Architecture

### Task 1 - Detection Pipeline

```
Input (image / video / webcam)
         │
         ▼
   YOLOv8n backbone (CSPDarknet)
         │
    Feature Pyramid Network (FPN)
         │
    Detection Head (3 scales)
         │
    NMS post-processing
         │
   Output: bbox + class label + confidence
         │
   Save annotated image/video to disk
```

The model was fine-tuned from YOLOv8n on ~1000 UAV images. Trained it for 50 epochs on a GPU.

### Task 2 - Fusion Pipeline

```
Radar reading   ───┐
Optical reading ───┤─► Weighted Linear Fusion ──► Threshold Logic ──► Decision
Acoustic reading───┘
```

Each sensor output is a float in [0, 1]. The fusion module applies per-sensor weights and sums to produce a fused score. The fused score is compared to two thresholds to produce one of three decisions.

---

## Model & Fusion Logic

### Why YOLOv8?
I picked YOLOv8n (nano) because:
- It's fast enough for real-time inference on a decent GPU or even CPU.
- Ultralytics makes training and inference super easy.
- Previous versions like v5 or v7 are okay, but v8 handles small objects better which is useful for drones.

I also thought about Faster R-CNN (too slow) or RT-DETR (too heavy for this), but YOLOv8n felt like the right balance.

### Why Weighted Fusion?
The fusion script basically just sums up sensor confidences with different weights based on how reliable they usually are outdoors (Radar: 0.40, Optical: 0.35, Acoustic: 0.25). 

I thought about using simple majority voting, but that ignores how confident each sensor actually is (e.g., radar being 95% sure shouldn't be treated same as being 51% sure). Dempster-Shafer or Bayesian networks sounded cool but are overkill and need a lot of probability data we don't have. Weighted linear fusion is just way simpler to tune and debug.

---

## Assumptions & Limits
- Assuming sensor data is already pre-processed into a 0-1 score.
- The classes might look too similar at a distance in real life, but we assume the dataset has enough variety.
- Static weights are used, but a real system should probably adjust them dynamically (like giving camera less weight at night).
- No tracking over time, it just decides frame-by-frame.
- Model trained on a tiny public dataset, so it'll probably fail on weird edge cases.

---

## Future Improvements
- Get a bigger, domain-specific dataset.
- Add a temporal tracker like DeepSORT to avoid single-frame false positives.
- Run on edge devices with TensorRT.
