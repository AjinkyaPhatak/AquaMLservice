import random
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

try:
    from .model import RiskPredictionCNN
except ImportError:
    from model import RiskPredictionCNN

IMAGE_SIZE = 224
TRAIN_SPLIT = 0.8
SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class ImageDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: Callable) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), label


def build_transforms() -> tuple[Callable, Callable]:
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )
    return train_transform, val_transform


def collect_samples(data_dir: Path) -> tuple[list[str], list[tuple[Path, int]]]:
    class_names = sorted(directory.name for directory in data_dir.iterdir() if directory.is_dir())
    class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

    samples: list[tuple[Path, int]] = []
    for class_name in class_names:
        class_dir = data_dir / class_name
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file():
                samples.append((image_path, class_to_idx[class_name]))

    return class_names, samples


def stratified_split(
    samples: list[tuple[Path, int]],
    num_classes: int,
    train_split: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    rng = random.Random(seed)
    by_class: dict[int, list[tuple[Path, int]]] = {class_idx: [] for class_idx in range(num_classes)}

    for sample in samples:
        by_class[sample[1]].append(sample)

    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    for class_idx in range(num_classes):
        class_samples = by_class[class_idx]
        rng.shuffle(class_samples)

        if len(class_samples) <= 1:
            train_samples.extend(class_samples)
            continue

        train_count = int(len(class_samples) * train_split)
        train_count = max(1, min(train_count, len(class_samples) - 1))

        train_samples.extend(class_samples[:train_count])
        val_samples.extend(class_samples[train_count:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += labels.size(0)

    average_loss = total_loss / max(1, total_samples)
    accuracy = (total_correct / total_samples) * 100 if total_samples else 0.0
    return average_loss, accuracy


def create_grad_scaler(use_cuda: bool):
    amp_module = getattr(torch, "amp", None)
    if amp_module is not None and hasattr(amp_module, "GradScaler"):
        return amp_module.GradScaler("cuda", enabled=use_cuda)
    return torch.cuda.amp.GradScaler(enabled=use_cuda)


def autocast_context(use_cuda: bool):
    amp_module = getattr(torch, "amp", None)
    if amp_module is not None and hasattr(amp_module, "autocast"):
        return amp_module.autocast("cuda", enabled=use_cuda)
    return torch.cuda.amp.autocast(enabled=use_cuda)


def main() -> None:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    service_dir = Path(__file__).resolve().parent
    data_dir = service_dir / "data"
    model_path = service_dir / "model.pth"

    if not data_dir.exists():
        raise FileNotFoundError("Dataset not found. Run python ml-service/setup_dataset.py first.")

    class_names, samples = collect_samples(data_dir)
    if not samples:
        raise RuntimeError("No images found in dataset directory.")

    train_transform, val_transform = build_transforms()
    train_samples, val_samples = stratified_split(
        samples=samples,
        num_classes=len(class_names),
        train_split=TRAIN_SPLIT,
        seed=SEED,
    )

    if not train_samples:
        raise RuntimeError("Training split is empty.")
    if not val_samples:
        raise RuntimeError("Validation split is empty.")

    train_dataset = ImageDataset(train_samples, train_transform)
    val_dataset = ImageDataset(val_samples, val_transform)

    use_cuda = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=use_cuda)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=use_cuda)

    device = torch.device("cuda" if use_cuda else "cpu")
    model = RiskPredictionCNN(num_classes=len(class_names), pretrained_backbone=True, dropout=0.25).to(device)
    if hasattr(model, "network"):
        for parameter in model.network.parameters():
            parameter.requires_grad = False

        for parameter in model.network.layer4.parameters():
            parameter.requires_grad = True

        for parameter in model.network.fc.parameters():
            parameter.requires_grad = True

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=3e-4,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )
    scaler = create_grad_scaler(use_cuda)

    best_val_accuracy = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    max_epochs = 15
    early_stopping_patience = 5

    for epoch in range(max_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with autocast_context(use_cuda):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        train_accuracy = (correct / total) * 100 if total else 0
        train_loss = running_loss / max(1, total)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_accuracy)

        print(
            f"Epoch {epoch + 1}/{max_epochs} - "
            f"train_loss: {train_loss:.4f} - "
            f"train_acc: {train_accuracy:.2f}% - "
            f"val_loss: {val_loss:.4f} - "
            f"val_acc: {val_accuracy:.2f}%"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": IMAGE_SIZE,
                    "mean": MEAN,
                    "std": STD,
                    "best_val_accuracy": best_val_accuracy,
                    "best_epoch": best_epoch,
                },
                model_path,
            )
            print(f"Saved new best model at epoch {best_epoch} with val_acc={best_val_accuracy:.2f}%")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= early_stopping_patience:
            print("Early stopping triggered.")
            break

    print(f"Best validation accuracy: {best_val_accuracy:.2f}% at epoch {best_epoch}")
    print(f"Model saved to {model_path}.")


if __name__ == "__main__":
    main()
