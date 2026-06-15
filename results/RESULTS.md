# Results

This project is configured for the small folder dataset experiment:

- 100 real images
- 100 fake images
- 160 training images
- 40 testing images
- 80/20 train/test split
- Labels: `real = 0`, `fake = 1`

Training and testing metrics are automatically written after running:

```bash
python train.py --data-root /path/to/data --output-dir runs --max-per-class 100
python test.py --data-root /path/to/data --checkpoint runs/best_model.pt --max-per-class 100
```

Generated files:

```text
runs/best_model.pt
runs/metrics.json
runs/test_metrics.json
```

## Example Table

Fill this table with your actual run metrics after training:

| Split | Accuracy | AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Test | add value | add value | add value | add value | add value |

## Notes

The small 100-real/100-fake setup is useful for a quick project demo. For more reliable performance, train and test on more images from different sources.
