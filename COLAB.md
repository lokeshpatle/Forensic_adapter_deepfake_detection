# Google Colab Cells

Use these cells if you want to run the project directly in Colab.

## Cell 1: GPU Check

```python
import torch

print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")
assert torch.cuda.is_available(), "Go to Runtime > Change runtime type > GPU"
```

## Cell 2: Mount Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

## Cell 3: Clone Your GitHub Project

After uploading this project to GitHub, replace `YOUR_USERNAME`.

```python
%cd /content
!git clone https://github.com/YOUR_USERNAME/forensics-lite.git
%cd /content/forensics-lite
```

## Cell 4: Install

```python
!pip install -r requirements.txt
```

## Cell 5: Check Dataset

```python
import glob, os

DATA_ROOT = "/content/drive/MyDrive/forAda_mydata"

real = glob.glob(DATA_ROOT + "/real/*")
fake = glob.glob(DATA_ROOT + "/fake/*")

print("real:", len(real))
print("fake:", len(fake))

assert os.path.isdir(DATA_ROOT + "/real")
assert os.path.isdir(DATA_ROOT + "/fake")
assert len(real) >= 100
assert len(fake) >= 100
```

## Cell 6: Train on 100 Real and 100 Fake

```python
!python train.py \
  --data-root /content/drive/MyDrive/forAda_mydata \
  --output-dir /content/drive/MyDrive/forensics_lite_runs \
  --max-per-class 100 \
  --epochs 5 \
  --batch-size 16
```

## Cell 7: Test

```python
!python test.py \
  --data-root /content/drive/MyDrive/forAda_mydata \
  --checkpoint /content/drive/MyDrive/forensics_lite_runs/best_model.pt \
  --max-per-class 100
```

## Cell 8: Predict One Image

```python
IMAGE_PATH = "/content/drive/MyDrive/forAda_mydata/fake/example.png"

!python predict.py \
  --image "$IMAGE_PATH" \
  --checkpoint /content/drive/MyDrive/forensics_lite_runs/best_model.pt
```
