# -*- coding: utf-8 -*-
"""
Face ID Encoder using ArcFace/IResNet architecture
For extracting facial identity features in SELFI-lite
"""
import torch
import torch.nn as nn
import torchvision.models as models
from pathlib import Path

from ..builder import MODELS


@MODELS.register_module()
class ArcFaceIDEncoder(nn.Module):
    """
    Face ID Encoder based on ResNet50 (simplified ArcFace)

    Args:
        backbone (str): Backbone architecture ('resnet50', 'resnet34')
        pretrained (bool): Use ImageNet pretrained weights
        frozen (bool): Freeze encoder weights during training
        out_dim (int): Output feature dimension (default: 512)
        checkpoint_path (str): Path to ArcFace pretrained checkpoint (optional)
    """
    def __init__(
        self,
        backbone='resnet50',
        pretrained=True,
        frozen=True,  # Usually frozen for ID encoder
        out_dim=512,
        checkpoint_path=None
    ):
        super().__init__()

        self.out_dim = out_dim

        # Load backbone
        if backbone == 'resnet50':
            base_model = models.resnet50(pretrained=pretrained)
            in_features = 2048
        elif backbone == 'resnet34':
            base_model = models.resnet34(pretrained=pretrained)
            in_features = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Remove the final FC layer
        self.features = nn.Sequential(*list(base_model.children())[:-1])

        # Add projection head to match ArcFace output dimension
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, out_dim),
            nn.BatchNorm1d(out_dim)
        )

        # Load pretrained ArcFace weights if provided
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            self.load_checkpoint(checkpoint_path)
            print(f"[ID Encoder] Loaded weights from {checkpoint_path}")

        # Freeze if specified
        if frozen:
            self.freeze()

        print(f"[ID Encoder] {backbone} initialized with output dim: {out_dim}")

    def load_checkpoint(self, checkpoint_path):
        """Load pretrained checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint

        # Remove 'module.' prefix if exists
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace('module.', '')
            new_state_dict[name] = v

        # Load with strict=False to allow partial loading
        self.load_state_dict(new_state_dict, strict=False)

    def freeze(self):
        """Freeze all parameters"""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def unfreeze(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True
        self.train()

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, 3, 224, 224)

        Returns:
            features: Face ID features of shape (B, out_dim)
        """
        # Extract features
        features = self.features(x)

        # Project to ID space
        id_features = self.projection(features)

        # L2 normalize (standard for ArcFace)
        id_features = nn.functional.normalize(id_features, p=2, dim=1)

        return id_features


@MODELS.register_module()
class SimpleIDEncoder(nn.Module):
    """
    Simplified ID Encoder for quick prototyping
    Uses EfficientNet or MobileNet as backbone

    Args:
        backbone (str): 'efficientnet_b0' or 'mobilenet_v3_small'
        pretrained (bool): Use ImageNet pretrained weights
        frozen (bool): Freeze encoder weights
        out_dim (int): Output feature dimension
    """
    def __init__(
        self,
        backbone='mobilenet_v3_small',
        pretrained=True,
        frozen=True,
        out_dim=512
    ):
        super().__init__()

        self.out_dim = out_dim

        if backbone == 'mobilenet_v3_small':
            base_model = models.mobilenet_v3_small(pretrained=pretrained)
            in_features = 576
            self.features = base_model.features
            self.pool = nn.AdaptiveAvgPool2d(1)
        elif backbone == 'efficientnet_b0':
            import timm
            base_model = timm.create_model('efficientnet_b0', pretrained=pretrained, num_classes=0)
            self.features = base_model
            self.pool = None
            in_features = base_model.num_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Projection head
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, out_dim),
            nn.BatchNorm1d(out_dim)
        )

        if frozen:
            self.freeze()

        print(f"[Simple ID Encoder] {backbone} initialized with output dim: {out_dim}")

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True
        self.train()

    def forward(self, x):
        features = self.features(x)

        if self.pool is not None:
            features = self.pool(features)

        id_features = self.projection(features)
        id_features = nn.functional.normalize(id_features, p=2, dim=1)

        return id_features


if __name__ == "__main__":
    # Test the ID encoder
    model = ArcFaceIDEncoder(pretrained=False, frozen=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output dim: {model.out_dim}")
