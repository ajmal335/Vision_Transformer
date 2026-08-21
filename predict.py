
import os

import torch
import matplotlib.pyplot as plt
import numpy as np

from config import (
    BATCH_SIZE,
    DEVICE,
    CLASS_NAMES,
    MODEL_DIR,
    RESULTS_DIR,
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

NUM_IMAGES = 12


# ============================================================
# Main Prediction Function
# ============================================================

def predict_images(
    model,
    dataset,
    num_images=12
):

    model.eval()

    images_list = []
    labels_list = []
    predictions_list = []
    confidence_list = []

    with torch.no_grad():

        for index in range(
            min(num_images, len(dataset))
        ):

            image, label = dataset[index]

            input_image = image.unsqueeze(
                0
            ).to(DEVICE)

            outputs = model(
                input_image
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

            images_list.append(
                image.cpu()
            )

            labels_list.append(
                label
            )

            predictions_list.append(
                prediction.item()
            )

            confidence_list.append(
                confidence.item() * 100
            )

    return (
        images_list,
        labels_list,
        predictions_list,
        confidence_list
    )


# ============================================================
# Convert Normalized Image for Display
# ============================================================

def denormalize(image):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = image * std + mean

    image = torch.clamp(
        image,
        0,
        1
    )

    return image


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Pretrained Vision Transformer Prediction")
    print("=" * 60)

    print(
        f"Device     : {DEVICE}"
    )

    print(
        f"Model      : {MODEL_PATH}"
    )

    print(
        f"Images     : {NUM_IMAGES}"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # Check Model
    # --------------------------------------------------------

    if not os.path.exists(
        MODEL_PATH
    ):

        raise FileNotFoundError(
            f"Model checkpoint not found: "
            f"{MODEL_PATH}"
        )


    # --------------------------------------------------------
    # Load Dataset
    # --------------------------------------------------------

    print()
    print("Loading CIFAR-10 test dataset...")

    _, test_dataset = get_datasets()

    print(
        f"Test samples: {len(test_dataset)}"
    )


    # --------------------------------------------------------
    # Load Model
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

    print(
        "Model loaded successfully!"
    )


    # --------------------------------------------------------
    # Generate Predictions
    # --------------------------------------------------------

    print()
    print("Generating predictions...")

    (
        images,
        labels,
        predictions,
        confidences
    ) = predict_images(
        model,
        test_dataset,
        NUM_IMAGES
    )


    # --------------------------------------------------------
    # Print Predictions
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("Prediction Results")
    print("=" * 60)

    for index in range(
        len(images)
    ):

        actual_class = CLASS_NAMES[
            labels[index]
        ]

        predicted_class = CLASS_NAMES[
            predictions[index]
        ]

        confidence = confidences[
            index
        ]

        status = (
            "CORRECT"
            if labels[index] == predictions[index]
            else "INCORRECT"
        )

        print(
            f"{index + 1:02d}. "
            f"Actual: {actual_class:<10} | "
            f"Predicted: {predicted_class:<10} | "
            f"Confidence: {confidence:6.2f}% | "
            f"{status}"
        )


    # --------------------------------------------------------
    # Create Visualization
    # --------------------------------------------------------

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    rows = 3
    cols = 4

    figure, axes = plt.subplots(
        rows,
        cols,
        figsize=(14, 10)
    )

    axes = axes.flatten()


    for index in range(
        len(images)
    ):

        display_image = denormalize(
            images[index]
        )

        display_image = (
            display_image
            .permute(1, 2, 0)
            .numpy()
        )

        axes[index].imshow(
            display_image
        )

        actual_class = CLASS_NAMES[
            labels[index]
        ]

        predicted_class = CLASS_NAMES[
            predictions[index]
        ]

        confidence = confidences[
            index
        ]

        if labels[index] == predictions[index]:

            title = (
                f"Actual: {actual_class}\n"
                f"Pred: {predicted_class} "
                f"({confidence:.1f}%)"
            )

            axes[index].set_title(
                title,
                fontsize=10
            )

        else:

            title = (
                f"Actual: {actual_class}\n"
                f"Pred: {predicted_class} "
                f"({confidence:.1f}%)"
            )

            axes[index].set_title(
                title,
                fontsize=10
            )

        axes[index].axis(
            "off"
        )


    # Hide unused axes

    for index in range(
        len(images),
        len(axes)
    ):

        axes[index].axis(
            "off"
        )


    plt.suptitle(
        "Vision Transformer — CIFAR-10 Predictions",
        fontsize=16
    )

    plt.tight_layout()


    # --------------------------------------------------------
    # Save Visualization
    # --------------------------------------------------------

    output_path = os.path.join(
        RESULTS_DIR,
        "predictions.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print()
    print("=" * 60)
    print("Prediction completed!")
    print("=" * 60)

    print(
        f"Visualization saved to: "
        f"{output_path}"
    )

    print("=" * 60)

    plt.show()
