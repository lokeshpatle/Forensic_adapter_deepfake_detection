import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.forensics_lite.data import build_datasets
from src.forensics_lite.metrics import compute_binary_metrics
from src.forensics_lite.model import build_model
from src.forensics_lite.utils import set_seed, get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Train a lightweight real/fake image detector.")
    parser.add_argument("--data-root", required=True, help="Dataset root containing real/ and fake/ folders.")
    parser.add_argument("--output-dir", default="runs", help="Directory for checkpoints and metrics.")
    parser.add_argument("--max-per-class", type=int, default=100, help="Maximum images per class to use.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--model-name", default="efficientnet_b0", choices=["efficientnet_b0", "resnet18"])
    parser.add_argument("--seed", type=int, default=1020)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_probs = []
    all_labels = []

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.float().to(device)

        with torch.set_grad_enabled(training):
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        probs = torch.sigmoid(logits).detach().cpu()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.detach().cpu().long().tolist())
        total_loss += loss.item() * images.size(0)

    metrics = compute_binary_metrics(all_labels, all_probs)
    metrics["loss"] = total_loss / max(1, len(loader.dataset))
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    train_set, test_set = build_datasets(
        data_root=args.data_root,
        image_size=args.image_size,
        max_per_class=args.max_per_class,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    print(f"Train images: {len(train_set)}")
    print(f"Test images: {len(test_set)}")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(args.model_name).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_auc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        test_metrics = run_epoch(model, test_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "test": test_metrics,
        }
        history.append(row)

        print(f"Train: {train_metrics}")
        print(f"Test : {test_metrics}")

        score = test_metrics.get("auc", 0.0)
        if score >= best_auc:
            best_auc = score
            checkpoint = {
                "model_name": args.model_name,
                "state_dict": model.state_dict(),
                "image_size": args.image_size,
                "class_names": ["real", "fake"],
            }
            torch.save(checkpoint, output_dir / "best_model.pt")
            print(f"Saved best checkpoint to {output_dir / 'best_model.pt'}")

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Metrics saved to {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
