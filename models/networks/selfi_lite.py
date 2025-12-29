# -*- coding: utf-8 -*-
"""
SELFI-lite: Lightweight deepfake detector for images
Combines CLIP visual features with face ID features

Architecture:
- CLIP ViT-B/32 for general visual features
- ArcFace for face identity features
- Concatenate + MLP head for classification
"""
import torch
import torch.nn as nn

from ..builder import MODELS


@MODELS.register_module()
class SELFILite(nn.Module):
    """
    SELFI-lite model for image-based deepfake detection

    Args:
        clip_cfg (dict): Config for CLIP backbone
        id_cfg (dict): Config for ID encoder
        hidden_dim (int): Hidden dimension for MLP head
        dropout (float): Dropout rate
        use_id_features (bool): Whether to use ID features (if False, only CLIP)
    """
    def __init__(
        self,
        clip_cfg=dict(type='CLIPBackbone'),
        id_cfg=dict(type='ArcFaceIDEncoder', frozen=True),
        hidden_dim=512,
        dropout=0.3,
        use_id_features=True
    ):
        super().__init__()

        # Build CLIP backbone
        self.clip = MODELS.build(clip_cfg)

        # Build ID encoder
        self.use_id_features = use_id_features
        if use_id_features:
            self.id_encoder = MODELS.build(id_cfg)
            in_dim = self.clip.out_dim + self.id_encoder.out_dim
        else:
            self.id_encoder = None
            in_dim = self.clip.out_dim

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        print(f"[SELFI-lite] Initialized with input dim: {in_dim}, hidden dim: {hidden_dim}")
        print(f"[SELFI-lite] Use ID features: {use_id_features}")

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, 3, 224, 224)

        Returns:
            dict with 'cls': logits of shape (B,) or (B, 1)
        """
        # Extract CLIP features
        f_clip = self.clip(x)

        # Extract ID features if enabled
        if self.use_id_features:
            with torch.no_grad():
                f_id = self.id_encoder(x)

            # Concatenate features
            feat = torch.cat([f_clip, f_id], dim=1)
        else:
            feat = f_clip

        # Classification
        logit = self.head(feat).squeeze(-1)

        return {"cls": logit}


@MODELS.register_module()
class SELFILiteLight(nn.Module):
    """
    Even lighter version of SELFI-lite
    Uses smaller backbones for faster training/inference

    Args:
        clip_cfg (dict): Config for CLIP backbone (should use Light version)
        hidden_dim (int): Hidden dimension for MLP head
        dropout (float): Dropout rate
    """
    def __init__(
        self,
        clip_cfg=dict(type='CLIPBackboneLight'),
        hidden_dim=256,
        dropout=0.2
    ):
        super().__init__()

        # Build CLIP backbone (light version)
        self.clip = MODELS.build(clip_cfg)

        in_dim = self.clip.out_dim

        # Simpler classification head
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        print(f"[SELFI-lite Light] Initialized with input dim: {in_dim}, hidden dim: {hidden_dim}")

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, 3, 224, 224)

        Returns:
            dict with 'cls': logits of shape (B,) or (B, 1)
        """
        # Extract CLIP features
        f_clip = self.clip(x)

        # Classification
        logit = self.head(f_clip).squeeze(-1)

        return {"cls": logit}


@MODELS.register_module()
class SELFILiteWithAttention(nn.Module):
    """
    SELFI-lite with attention mechanism to fuse CLIP and ID features

    Args:
        clip_cfg (dict): Config for CLIP backbone
        id_cfg (dict): Config for ID encoder
        hidden_dim (int): Hidden dimension
        dropout (float): Dropout rate
    """
    def __init__(
        self,
        clip_cfg=dict(type='CLIPBackbone'),
        id_cfg=dict(type='ArcFaceIDEncoder', frozen=True),
        hidden_dim=512,
        dropout=0.3
    ):
        super().__init__()

        self.clip = MODELS.build(clip_cfg)
        self.id_encoder = MODELS.build(id_cfg)

        # Attention layer
        in_dim = self.clip.out_dim + self.id_encoder.out_dim
        self.attention = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.Tanh(),
            nn.Linear(in_dim, 2),
            nn.Softmax(dim=1)
        )

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        print(f"[SELFI-lite Attention] Initialized with input dim: {in_dim}")

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, 3, 224, 224)

        Returns:
            dict with 'cls': logits of shape (B,) or (B, 1)
        """
        # Extract features
        f_clip = self.clip(x)

        with torch.no_grad():
            f_id = self.id_encoder(x)

        # Concatenate
        feat = torch.cat([f_clip, f_id], dim=1)

        # Compute attention weights
        attn_weights = self.attention(feat)  # (B, 2)

        # Apply attention
        f_clip_weighted = f_clip * attn_weights[:, 0:1]
        f_id_weighted = f_id * attn_weights[:, 1:2]
        feat_attended = torch.cat([f_clip_weighted, f_id_weighted], dim=1)

        # Classification
        logit = self.head(feat_attended).squeeze(-1)

        return {"cls": logit}


if __name__ == "__main__":
    # Test SELFI-lite
    print("Testing SELFILite...")
    model = SELFILite(
        clip_cfg=dict(type='CLIPBackbone', pretrained=False),
        id_cfg=dict(type='ArcFaceIDEncoder', pretrained=False, frozen=True),
        use_id_features=True
    )

    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out['cls'].shape}")
    print(f"Output: {out}")
