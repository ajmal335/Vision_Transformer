import torch
import torch.nn as nn

from config import (
    IMAGE_SIZE,
    PATCH_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    MLP_DIM,
    DROPOUT,
    NUM_CLASSES,
)


# ============================================
# Patch Embedding
# ============================================

class PatchEmbedding(nn.Module):

    def __init__(
        self,
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=3,
        embedding_dim=EMBEDDING_DIM
    ):
        super().__init__()

        self.num_patches = (
            image_size // patch_size
        ) ** 2

        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):

        # Input:
        # [B, 3, 224, 224]

        x = self.projection(x)

        # [B, 256, 14, 14]

        x = x.flatten(2)

        # [B, 256, 196]

        x = x.transpose(1, 2)

        # [B, 196, 256]

        return x


# ============================================
# Transformer Encoder Block
# ============================================

class TransformerEncoderBlock(nn.Module):

    def __init__(
        self,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        mlp_dim=MLP_DIM,
        dropout=DROPOUT
    ):
        super().__init__()

        # Layer Normalization
        self.norm1 = nn.LayerNorm(
            embedding_dim
        )

        # Multi-Head Self-Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Second Layer Normalization
        self.norm2 = nn.LayerNorm(
            embedding_dim
        )

        # Feed Forward Network
        self.mlp = nn.Sequential(

            nn.Linear(
                embedding_dim,
                mlp_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                mlp_dim,
                embedding_dim
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        # ====================================
        # Self-Attention
        # ====================================

        normalized_x = self.norm1(x)

        attention_output, _ = self.attention(
            normalized_x,
            normalized_x,
            normalized_x
        )

        # Residual connection
        x = x + attention_output

        # ====================================
        # Feed Forward Network
        # ====================================

        normalized_x = self.norm2(x)

        mlp_output = self.mlp(
            normalized_x
        )

        # Residual connection
        x = x + mlp_output

        return x


# ============================================
# Vision Transformer
# ============================================

class VisionTransformer(nn.Module):

    def __init__(
        self,
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=3,
        num_classes=NUM_CLASSES,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        mlp_dim=MLP_DIM,
        dropout=DROPOUT
    ):
        super().__init__()

        # ====================================
        # Patch Embedding
        # ====================================

        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embedding_dim=embedding_dim
        )

        num_patches = (
            self.patch_embedding.num_patches
        )

        # ====================================
        # CLS Token
        # ====================================

        self.cls_token = nn.Parameter(
            torch.randn(
                1,
                1,
                embedding_dim
            )
        )

        # ====================================
        # Positional Embedding
        # ====================================

        self.position_embedding = nn.Parameter(
            torch.randn(
                1,
                num_patches + 1,
                embedding_dim
            )
        )

        # ====================================
        # Dropout
        # ====================================

        self.dropout = nn.Dropout(
            dropout
        )

        # ====================================
        # Transformer Encoder
        # ====================================

        self.encoder = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )

        # ====================================
        # Final Normalization
        # ====================================

        self.norm = nn.LayerNorm(
            embedding_dim
        )

        # ====================================
        # Classification Head
        # ====================================

        self.classifier = nn.Linear(
            embedding_dim,
            num_classes
        )

    def forward(self, x):

        # ====================================
        # 1. Patch Embedding
        # ====================================

        x = self.patch_embedding(x)

        # [B, 196, 256]

        # ====================================
        # 2. Add CLS Token
        # ====================================

        batch_size = x.shape[0]

        cls_tokens = self.cls_token.expand(
            batch_size,
            -1,
            -1
        )

        x = torch.cat(
            (cls_tokens, x),
            dim=1
        )

        # [B, 197, 256]

        # ====================================
        # 3. Add Positional Embedding
        # ====================================

        x = x + self.position_embedding

        x = self.dropout(x)

        # ====================================
        # 4. Transformer Encoder
        # ====================================

        x = self.encoder(x)

        # [B, 197, 256]

        # ====================================
        # 5. Extract CLS Token
        # ====================================

        cls_output = x[:, 0]

        # [B, 256]

        # ====================================
        # 6. Final Normalization
        # ====================================

        cls_output = self.norm(
            cls_output
        )

        # ====================================
        # 7. Classification
        # ====================================

        logits = self.classifier(
            cls_output
        )

        # [B, 10]

        return logits


# ============================================
# Test Model
# ============================================

if __name__ == "__main__":

    print("=" * 50)
    print("Vision Transformer Model Test")
    print("=" * 50)

    model = VisionTransformer()

    # Fake batch of 2 RGB images
    images = torch.randn(
        2,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    output = model(images)

    print("Input shape :", images.shape)
    print("Output shape:", output.shape)

    print(
        "Number of patches:",
        model.patch_embedding.num_patches
    )

    print(
        "Number of parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    print("=" * 50)
    print("Model test completed!")
    print("=" * 50)