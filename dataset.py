import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import (
    DATA_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
)


# ============================================
# CIFAR-10 Normalization
# ============================================

CIFAR10_MEAN = (
    0.4914,
    0.4822,
    0.4465
)

CIFAR10_STD = (
    0.2470,
    0.2435,
    0.2616
)


# ============================================
# Transforms
# ============================================

train_transform = transforms.Compose([

    # CIFAR-10 images are 32x32.
    # ViT expects 224x224.
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    # Data augmentation
    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    # Convert PIL image to Tensor
    transforms.ToTensor(),

    # Normalize
    transforms.Normalize(
        CIFAR10_MEAN,
        CIFAR10_STD
    )
])


test_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        CIFAR10_MEAN,
        CIFAR10_STD
    )
])


# ============================================
# Create Datasets
# ============================================

def get_datasets():

    train_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=test_transform
    )

    return train_dataset, test_dataset


# ============================================
# Create DataLoaders
# ============================================

def get_dataloaders():

    train_dataset, test_dataset = get_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader


# ============================================
# Test Dataset
# ============================================

if __name__ == "__main__":

    train_loader, test_loader = get_dataloaders()

    images, labels = next(
        iter(train_loader)
    )

    print("=" * 50)
    print("CIFAR-10 Dataset")
    print("=" * 50)

    print(
        "Training samples:",
        len(train_loader.dataset)
    )

    print(
        "Test samples:",
        len(test_loader.dataset)
    )

    print(
        "Batch image shape:",
        images.shape
    )

    print(
        "Batch label shape:",
        labels.shape
    )

    print(
        "First 10 labels:",
        labels[:10]
    )

    print(
        "Image minimum:",
        images.min().item()
    )

    print(
        "Image maximum:",
        images.max().item()
    )

    print("=" * 50)