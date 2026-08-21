
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    DEVICE,
    MODEL_DIR,
)

from dataset import get_datasets
from pretrained_model import PretrainedViT


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_pretrained_vit.pth"
)


# ============================================================
# Evaluation
# ============================================================

def evaluate(model, data_loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = running_loss / total

    accuracy = (
        correct / total
    ) * 100

    return average_loss, accuracy


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Pretrained Vision Transformer Evaluation")
    print("=" * 60)

    print(f"Device       : {DEVICE}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Model        : {MODEL_PATH}")

    print("=" * 60)


    # --------------------------------------------------------
    # Check checkpoint
    # --------------------------------------------------------

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )


    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print()
    print("Loading CIFAR-10 test dataset...")

    _, test_dataset = get_datasets()

    print(
        f"Test samples: {len(test_dataset)}"
    )


    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )


    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print()
    print("Loading trained ViT...")

    model = PretrainedViT(
        num_classes=10
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint
    )

    model = model.to(DEVICE)


    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()


    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    print()
    print("Evaluating model...")
    print()

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion
    )


    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("=" * 60)
    print("Evaluation Results")
    print("=" * 60)

    print(
        f"Test Loss     : {test_loss:.4f}"
    )

    print(
        f"Test Accuracy : {test_accuracy:.2f}%"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    os.makedirs(
        "results",
        exist_ok=True
    )

    metrics_path = (
        "results/test_metrics.txt"
    )

    with open(
        metrics_path,
        "w"
    ) as file:

        file.write(
            "Pretrained Vision Transformer Evaluation\n"
        )

        file.write(
            "=" * 50 + "\n"
        )

        file.write(
            f"Test Loss: {test_loss:.4f}\n"
        )

        file.write(
            f"Test Accuracy: {test_accuracy:.2f}%\n"
        )

    print(
        f"Metrics saved to: {metrics_path}"
    )

    print("=" * 60)
