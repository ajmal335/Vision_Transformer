import torch
import torch.nn as nn

from transformers import ViTForImageClassification


class PretrainedViT(nn.Module):

    def __init__(self, num_classes=10):

        super().__init__()

        self.model = ViTForImageClassification.from_pretrained(
            "google/vit-base-patch16-224",
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )

        # Freeze the pretrained ViT
        for param in self.model.vit.parameters():
            param.requires_grad = False

        # Classification head remains trainable
        for param in self.model.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):

        outputs = self.model(
            pixel_values=x
        )

        return outputs.logits


if __name__ == "__main__":

    print("=" * 60)
    print("Pretrained ViT - Frozen Transfer Learning")
    print("=" * 60)

    model = PretrainedViT(
        num_classes=10
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_params = total_params - trainable_params

    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")
    print(f"Frozen parameters    : {frozen_params:,}")

    images = torch.randn(
        2,
        3,
        224,
        224
    )

    outputs = model(images)

    print()
    print("Input shape :", images.shape)
    print("Output shape:", outputs.shape)

    print("=" * 60)
    print("Model test completed!")
    print("=" * 60)