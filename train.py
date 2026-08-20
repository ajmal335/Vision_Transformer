import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    DEVICE,
    SEED,
    MODEL_DIR,
)

from dataset import get_datasets
from pretrained_model import PretrainedViT


# ============================================
# Reproducibility
# ============================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================
# Validation Configuration
# ============================================

VALIDATION_SIZE = 5000


# ============================================
# Create Model Directory
# ============================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================
# Validation Function
# ============================================

def validate(
    model,
    data_loader,
    criterion
):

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

    average_loss = (
        running_loss / total
    )

    accuracy = (
        correct / total
    ) * 100

    return average_loss, accuracy


# ============================================
# Main Training
# ============================================

if __name__ == "__main__":

    print("=" * 60)
    print("Pretrained Vision Transformer Training")
    print("=" * 60)

    print(
        f"Device            : {DEVICE}"
    )

    print(
        f"Batch size        : {BATCH_SIZE}"
    )

    print(
        f"Epochs            : {EPOCHS}"
    )

    print(
        f"Learning rate     : {LEARNING_RATE}"
    )

    print(
        f"Weight decay      : {WEIGHT_DECAY}"
    )

    print(
        f"Validation images : {VALIDATION_SIZE}"
    )

    print("=" * 60)


    # ========================================
    # Load Dataset
    # ========================================

    train_dataset, test_dataset = get_datasets()


    # ========================================
    # Train / Validation Split
    # ========================================

    train_size = (
        len(train_dataset)
        - VALIDATION_SIZE
    )

    train_subset, val_subset = random_split(
        train_dataset,
        [
            train_size,
            VALIDATION_SIZE
        ],
        generator=torch.Generator().manual_seed(
            SEED
        )
    )


    # ========================================
    # DataLoaders
    # ========================================

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )


    # ========================================
    # Model
    # ========================================

    model = PretrainedViT(
        num_classes=10
    ).to(DEVICE)


    # ========================================
    # Parameter Information
    # ========================================

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_parameters = (
        total_parameters
        - trainable_parameters
    )


    print(
        f"Total parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_parameters:,}"
    )

    print(
        f"Frozen parameters    : "
        f"{frozen_parameters:,}"
    )

    print("=" * 60)


    # ========================================
    # Loss Function
    # ========================================

    criterion = nn.CrossEntropyLoss()


    # ========================================
    # Optimizer
    # ========================================

    # IMPORTANT:
    # Only train parameters that require gradients.

    trainable_params = filter(
        lambda p: p.requires_grad,
        model.parameters()
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


    # ========================================
    # Learning Rate Scheduler
    # ========================================

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )


    # ========================================
    # Best Validation Accuracy
    # ========================================

    best_val_accuracy = 0.0


    # ========================================
    # Training Loop
    # ========================================

    for epoch in range(EPOCHS):

        model.train()

        # Keep the pretrained ViT frozen
        model.model.vit.eval()

        running_loss = 0.0
        correct = 0
        total = 0


        # ------------------------------------
        # Training
        # ------------------------------------

        for batch_index, (
            images,
            labels
        ) in enumerate(train_loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)


            # Clear gradients
            optimizer.zero_grad()


            # Forward pass
            outputs = model(images)


            # Calculate loss
            loss = criterion(
                outputs,
                labels
            )


            # Backpropagation
            loss.backward()


            # Update classifier
            optimizer.step()


            # Statistics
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


            # --------------------------------
            # Progress
            # --------------------------------

            if (
                batch_index + 1
            ) % 100 == 0:

                current_loss = (
                    running_loss / total
                )

                current_accuracy = (
                    correct / total
                ) * 100

                print(
                    f"Epoch "
                    f"[{epoch + 1}/{EPOCHS}] "
                    f"Batch "
                    f"[{batch_index + 1}/"
                    f"{len(train_loader)}] "
                    f"Loss: {current_loss:.4f} "
                    f"Accuracy: "
                    f"{current_accuracy:.2f}%"
                )


        # ====================================
        # Training Metrics
        # ====================================

        train_loss = (
            running_loss / total
        )

        train_accuracy = (
            correct / total
        ) * 100


        # ====================================
        # Validation
        # ====================================

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion
        )


        # ====================================
        # Scheduler
        # ====================================

        scheduler.step()


        current_lr = (
            optimizer.param_groups[0]["lr"]
        )


        # ====================================
        # Print Epoch Results
        # ====================================

        print()
        print("-" * 60)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}]"
        )

        print(
            f"Train Loss     : "
            f"{train_loss:.4f}"
        )

        print(
            f"Train Accuracy : "
            f"{train_accuracy:.2f}%"
        )

        print(
            f"Val Loss       : "
            f"{val_loss:.4f}"
        )

        print(
            f"Val Accuracy   : "
            f"{val_accuracy:.2f}%"
        )

        print(
            f"Learning Rate  : "
            f"{current_lr:.6f}"
        )

        print("-" * 60)


        # ====================================
        # Save Best Model
        # ====================================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            model_path = os.path.join(
                MODEL_DIR,
                "best_pretrained_vit.pth"
            )

            torch.save(
                model.state_dict(),
                model_path
            )

            print(
                f"Best model saved to: "
                f"{model_path}"
            )


    # ========================================
    # Training Completed
    # ========================================

    print()
    print("=" * 60)
    print("Pretrained ViT Training Completed!")
    print("=" * 60)

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print(
        "Best model:",
        os.path.join(
            MODEL_DIR,
            "best_pretrained_vit.pth"
        )
    )

    print("=" * 60)