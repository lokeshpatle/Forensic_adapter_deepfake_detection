# Forensics Lite: Real vs Fake Face Image Detector

Lightweight deepfake image classifier inspired by **Forensics Adapter: Adapting CLIP for Generalizable Face Forgery Detection**.

This project is designed for a simple folder dataset:

```text
data/
  real/
    image_001.png
    image_002.png
  fake/
    image_001.png
    image_002.png
```

It trains a compact binary image classifier and predicts whether a face image is **real** or **fake**.

## Why This Project Exists

The original ForensicsAdapter repository is a research implementation for generalizable face forgery detection. It expects DeepfakeBench-style metadata, masks, patch labels, and research-specific configuration.

This project is a lightweight practical version for small folder datasets like:

```text
real/*.png
fake/*.png
```

It is easier to train, test, and run prediction on Google Colab or a local machine.

## Credit

This project is inspired by:

- Original repository: [OUC-VAS/ForensicsAdapter](https://github.com/OUC-VAS/ForensicsAdapter)
- Paper: **Forensics Adapter: Adapting CLIP for Generalizable Face Forgery Detection**, CVPR 2025
- Authors: Xinjie Cui, Yuezun Li, Ao Luo, Jiaran Zhou, Junyu Dong

If this project or the original method helps your work, please cite the original paper:

```bibtex
@InProceedings{Cui_2025_CVPR,
    author    = {Cui, Xinjie and Li, Yuezun and Luo, Ao and Zhou, Jiaran and Dong, Junyu},
    title     = {Forensics Adapter: Adapting CLIP for Generalizable Face Forgery Detection},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {19207-19217}
}
```

## Important Difference From ForensicsAdapter

This is **not** the full ForensicsAdapter research model. The original model uses CLIP adaptation and mask/patch-level supervision. This lightweight version uses transfer learning for binary image classification so that it can run easily on a small `real/` and `fake/` folder dataset.

## Results Included

The included setup is based on a small experiment format:

- 100 real images
- 100 fake images
- 80/20 train/test split
- Binary classification: `real = 0`, `fake = 1`

After training, your metrics are saved to:

```text
runs/metrics.json
```

A short results template is included in [results/RESULTS.md](results/RESULTS.md).

## Install

```bash
git clone https://github.com/YOUR_USERNAME/forensics-lite.git
cd forensics-lite
pip install -r requirements.txt
```

## Train

```bash
python train.py \
  --data-root /path/to/data \
  --output-dir runs \
  --max-per-class 100 \
  --epochs 5 \
  --batch-size 16
```

For Google Colab, your data path may look like:

```bash
python train.py \
  --data-root /content/drive/MyDrive/forAda_mydata \
  --output-dir /content/drive/MyDrive/forensics_lite_runs \
  --max-per-class 100 \
  --epochs 5 \
  --batch-size 16
```

## Test

```bash
python test.py \
  --data-root /path/to/data \
  --checkpoint runs/best_model.pt \
  --max-per-class 100
```

## Predict One Image

```bash
python predict.py \
  --image /path/to/image.png \
  --checkpoint runs/best_model.pt
```

Example output:

```text
Prediction: fake
Fake probability: 0.8732
Real probability: 0.1268
```

## Colab Quick Start

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
git clone https://github.com/YOUR_USERNAME/forensics-lite.git
cd forensics-lite
pip install -r requirements.txt
```

```bash
python train.py \
  --data-root /content/drive/MyDrive/forAda_mydata \
  --output-dir /content/drive/MyDrive/forensics_lite_runs \
  --max-per-class 100 \
  --epochs 5 \
  --batch-size 16
```

## Project Structure

```text
forensics-lite/
  README.md
  requirements.txt
  train.py
  test.py
  predict.py
  src/
    forensics_lite/
      data.py
      model.py
      metrics.py
      utils.py
  configs/
    example_config.yaml
  results/
    RESULTS.md
```

## Notes

- Use a GPU if possible.
- Small datasets can overfit quickly.
- Do not treat predictions as forensic proof. This is a research/learning project.
- For stronger generalization, use larger and more diverse datasets.
