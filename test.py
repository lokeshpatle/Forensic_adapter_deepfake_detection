import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.forensics_lite.data import build_datasets
from src.forensics_lite.metrics import compute_binary_metrics
from src.forensics_lite.model import build_model
from src.forensics_lite.utils import get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Test a lightweight real/fake image detector.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1020)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device()

    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = int(checkpoint.get("image_size", 224))
    model_name = checkpoint.get("model_name", "efficientnet_b0")

    _, test_set = build_datasets(
        data_root=args.data_root,
        image_size=image_size,
        max_per_class=args.max_per_class,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(model_name, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.float().to(device)
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits).cpu()

            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().long().tolist())
            total_loss += loss.item() * images.size(0)

    metrics = compute_binary_metrics(all_labels, all_probs)
    metrics["loss"] = total_loss / max(1, len(test_set))

    print(json.dumps(metrics, indent=2))

    output_path = Path(args.checkpoint).parent / "test_metrics.json"
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved test metrics to {output_path}")


if __name__ == "__main__":
    main()
