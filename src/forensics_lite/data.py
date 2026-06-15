import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class RealFakeImageDataset(Dataset):
    def __init__(self, samples, image_size, training=False):
        self.samples = samples
        steps = [transforms.Resize((image_size, image_size))]
        if training:
            steps.append(transforms.RandomHorizontalFlip(p=0.5))
        steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def list_images(folder):
    folder = Path(folder)
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS])


def build_datasets(data_root, image_size=224, max_per_class=100, train_ratio=0.8, seed=1020):
    data_root = Path(data_root)
    real_dir = data_root / "real"
    fake_dir = data_root / "fake"

    if not real_dir.exists():
        raise FileNotFoundError(f"Missing folder: {real_dir}")
    if not fake_dir.exists():
        raise FileNotFoundError(f"Missing folder: {fake_dir}")

    real_images = list_images(real_dir)
    fake_images = list_images(fake_dir)

    if len(real_images) < max_per_class:
        raise ValueError(f"Need at least {max_per_class} real images, found {len(real_images)}")
    if len(fake_images) < max_per_class:
        raise ValueError(f"Need at least {max_per_class} fake images, found {len(fake_images)}")

    rng = random.Random(seed)
    rng.shuffle(real_images)
    rng.shuffle(fake_images)

    real_images = real_images[:max_per_class]
    fake_images = fake_images[:max_per_class]

    real_samples = [(p, 0) for p in real_images]
    fake_samples = [(p, 1) for p in fake_images]

    real_cut = int(len(real_samples) * train_ratio)
    fake_cut = int(len(fake_samples) * train_ratio)

    train_samples = real_samples[:real_cut] + fake_samples[:fake_cut]
    test_samples = real_samples[real_cut:] + fake_samples[fake_cut:]

    rng.shuffle(train_samples)
    rng.shuffle(test_samples)

    return RealFakeImageDataset(train_samples, image_size, training=True), RealFakeImageDataset(test_samples, image_size, training=False)
