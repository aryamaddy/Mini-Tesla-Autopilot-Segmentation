# Mini Tesla Autopilot — Real-Time Road Semantic Segmentation

![Autopilot Demo](autopilot_demo.gif)

## Project Overview

**Mini Tesla Autopilot** is a real-time, pixel-level semantic segmentation pipeline for autonomous driving built with PyTorch. Given a raw dashcam frame, the model classifies every pixel into **5 drivable-scene classes** and renders a live, semi-transparent Tesla-style perception overlay with an OpenCV FPS HUD:

| Class ID | Class Name | Overlay Color | Description |
| :---: | :--- | :--- | :--- |
| `0` | **Road** | Dark Brown `(64, 32, 32)` | Drivable road surface |
| `1` | **Lane Markings** | Red `(255, 0, 0)` | Solid and dashed lane lines |
| `2` | **Undrivable** | Grey `(128, 128, 96)` | Sky, buildings, terrain, roadside barriers |
| `3` | **Movable / Cars** | Green `(0, 255, 102)` | Dynamic road actors (vehicles, etc.) |
| `4` | **My Car** | Purple `(204, 0, 255)` | Ego-vehicle hood / dashboard silhouette |

---

## Tech Stack & Architecture

- **Framework**: PyTorch & `segmentation-models-pytorch` (SMP)
- **Model Architecture**: **U-Net** with a pretrained **ResNet34** encoder (`encoder_weights="imagenet"`) for multi-scale spatial feature extraction and skip-connection boundary recovery (`[B, 3, 288, 384]` $\rightarrow$ `[B, 5, 288, 384]`).
- **Dataset**: [`commaai/comma10k`](https://github.com/commaai/comma10k) (9,888 total annotated dashcam images at `1164x874`).
  - Trained on a **2,000-image subset** using an **80/20 train/validation split** (`1,600` train / `400` val, `random_state=42`).
  - Frames resized to **`384x288`** (`INTER_LINEAR` for RGB frames; **`INTER_NEAREST`** for segmentation masks to strictly avoid interpolating discrete RGB class labels into invalid boundary classes).
- **Training Setup**: `nn.CrossEntropyLoss()`, Adam optimizer (`lr=1e-4`), batch size `16`, `5` epochs on a Kaggle **NVIDIA T4 GPU**.
- **Video Inference**: Frame-by-frame OpenCV pipeline (`cv2.VideoCapture` $\rightarrow$ U-Net inference $\rightarrow$ `INTER_NEAREST` upscaling $\rightarrow$ 55/45 alpha blend + live FPS HUD).

---

## Results (5 Epochs on Kaggle T4 GPU)

### Summary Metrics

| Metric | Score |
| :--- | :--- |
| **Validation mIoU** | **0.8119 (81.2%)** |
| **Road IoU** | `0.906` |
| **Lane Markings IoU** | `0.482` |
| **Undrivable IoU** | `0.967` |
| **Movable / Cars IoU** | `0.728` |
| **My Car IoU** | `0.976` |
| **Live Video Inference Speed** | **26.2 FPS** (`960x540` highway dashcam footage with live OpenCV HUD) |

<details>
<summary>Epoch-by-Epoch Training Progression</summary>

| Epoch | Train Loss | Val Loss | Val mIoU | Road | Lane | Undrivable | Movable (Car) | My Car |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.5008 | 0.2470 | 0.5813 | 0.848 | 0.007 | 0.941 | 0.150 | 0.960 |
| 2 | 0.1893 | 0.1727 | 0.6773 | 0.869 | 0.138 | 0.952 | 0.466 | 0.961 |
| 3 | 0.1317 | 0.1285 | 0.7743 | 0.893 | 0.379 | 0.962 | 0.666 | 0.971 |
| 4 | 0.0995 | 0.1076 | 0.8027 | 0.903 | 0.460 | 0.966 | 0.710 | 0.974 |
| **5** | **0.0820** | **0.0986** | **0.8119** | **0.906** | **0.482** | **0.967** | **0.728** | **0.976** |

</details>

### Qualitative Validation Comparison

![Validation Predictions](assets/validation_results.png)

---

## Key Engineering Insights & Future Improvements

### Key Insights
1. **Severe Class Imbalance on Thin Lane Markings**: Standard unweighted `CrossEntropyLoss` achieves `0.906–0.976` IoU on dominant regions (Road, Undrivable, My Car) within 5 epochs, while thin **Lane Markings** plateau at `0.482` because lane pixels occupy only a tiny fraction of each frame.
2. **Label Integrity During Resizing**: Resizing segmentation masks with bilinear/bicubic interpolation blends RGB color boundaries (e.g., Road `(64, 32, 32)` + Lane `(255, 0, 0)`), corrupting class IDs. Using **`cv2.INTER_NEAREST`** during both preprocessing and mask upscaling preserves exact discrete class labels.
3. **Domain Generalization**: Even though the model was trained exclusively on `comma10k` dashcam clips, it generalizes cleanly to unseen Udacity highway dashcam video (`960x540`), tracking lanes and surrounding vehicles at **26.2 FPS**.

### Planned Improvements
- **Dice + Cross-Entropy Combo Loss**: Combine `CrossEntropyLoss` with `DiceLoss` (or Focal Loss) to directly optimize overlap on thin, underrepresented classes like lane markings.
- **Full Dataset Training**: Scale training from the 2,000-image rapid-iteration subset to the full **9,888-image** `comma10k` dataset with cosine LR scheduling and longer training (15–25 epochs).
- **Robustness Augmentations**: Add Albumentations pipelines (random brightness/contrast, rain/fog, motion blur, night simulation, horizontal flips) for adverse weather and low-light generalization.
- **ONNX & TensorRT Optimization**: Export the trained U-Net to **ONNX / TensorRT (FP16)** for lower-latency edge deployment beyond 26.2 FPS.

---

## Project Structure

```text
Mini-Tesla-Autopilot-Segmentation/
├── assets/
│   └── validation_results.png    # 3x3 validation comparison (frame, ground truth, overlay)
├── autopilot_demo.gif            # Live 26.2 FPS highway dashcam inference preview
├── autopilot_segmentation.ipynb  # End-to-end Kaggle training & inference notebook
├── autopilot_utils.py            # Shared palette, class mapping, U-Net builder & overlay helpers
├── train.py                      # Modular PyTorch training script with per-class IoU logging
├── infer.py                      # Real-time video, webcam, and image inference with FPS HUD
├── requirements.txt              # Core Python dependencies
└── .gitignore
```

---

## How to Run

### 1. Environment Setup

```bash
git clone https://github.com/aryamaddy/Mini-Tesla-Autopilot-Segmentation.git
cd Mini-Tesla-Autopilot-Segmentation

python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Download `comma10k` Dataset (for Training)

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/commaai/comma10k.git
cd comma10k
git sparse-checkout set imgs masks
cd ..
```

### 3. Train the Model

```bash
python train.py --data-dir comma10k --subset-size 2000 --epochs 5 --batch-size 16
```

Use `--subset-size 0` to train on all `9,888` images. The best checkpoint by validation mIoU is saved as `best_autopilot_model.pth`.

### 4. Run Real-Time Dashcam Inference

```bash
# Video file inference (saves autopilot_output.mp4 with live FPS HUD)
python infer.py --weights best_autopilot_model.pth --source dashcam_input.mp4 --output autopilot_output.mp4

# Single image inference
python infer.py --weights best_autopilot_model.pth --source sample_frame.jpg --output autopilot_output.png

# Live webcam preview
python infer.py --weights best_autopilot_model.pth --source 0 --show
```

You can also open [`autopilot_segmentation.ipynb`](autopilot_segmentation.ipynb) directly in **Kaggle** or **Google Colab** (T4 GPU) to reproduce the full workflow end-to-end.
