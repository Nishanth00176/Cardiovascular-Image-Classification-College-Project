"""Train a single-label retinal image classifier on pre-split image folders."""
import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def image_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def make_model(classes):
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
    return model


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            labels = labels.to(device)
            predictions = model(images.to(device)).argmax(1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    return correct / total if total else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    random.seed(42)
    torch.manual_seed(42)
    train = datasets.ImageFolder(args.data / "train", transform=image_transform())
    valid = datasets.ImageFolder(args.data / "val", transform=image_transform())
    if train.class_to_idx != valid.class_to_idx:
        raise ValueError("Train and validation class folders must match.")
    if len(train.classes) < 2:
        raise ValueError("At least two class folders are required.")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(valid, batch_size=args.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(len(train.classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    loss_fn = nn.CrossEntropyLoss()
    best = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        accuracy = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}: loss={loss_sum/len(train_loader):.4f}, val_accuracy={accuracy:.3f}")
        if accuracy > best:
            best = accuracy
            torch.save({"state_dict": model.state_dict(), "classes": train.classes}, args.output)


if __name__ == "__main__":
    main()
