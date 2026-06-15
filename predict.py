import argparse

import torch
from PIL import Image
from torchvision import transforms

from src.forensics_lite.model import build_model
from src.forensics_lite.utils import get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Predict whether one image is real or fake.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device()

    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = int(checkpoint.get("image_size", 224))
    model_name = checkpoint.get("model_name", "efficientnet_b0")

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    model = build_model(model_name, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with torch.no_grad():
        logit = model(tensor).squeeze()
        fake_prob = torch.sigmoid(logit).item()

    label = "fake" if fake_prob >= 0.5 else "real"
    real_prob = 1.0 - fake_prob

    print(f"Prediction: {label}")
    print(f"Fake probability: {fake_prob:.4f}")
    print(f"Real probability: {real_prob:.4f}")


if __name__ == "__main__":
    main()
