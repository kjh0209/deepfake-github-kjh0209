# -*- coding: utf-8 -*-
"""
CLIP ViT-B/32 Backbone for Deepfake Detection
Uses open_clip library for pretrained CLIP vision transformers
"""
import torch
import torch.nn as nn

try:
    import open_clip
    OPEN_CLIP_AVAILABLE = True
except ImportError:
    OPEN_CLIP_AVAILABLE = False
    print("Warning: open_clip not available, trying timm fallback")

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

from ..builder import MODELS


@MODELS.register_module()
class CLIPBackbone(nn.Module):
    """
    CLIP ViT-B/32 backbone using open_clip library

    Args:
        model_name (str): Model name (e.g., 'ViT-B-32', 'ViT-B-32-quickgelu')
        pretrained (str): Pretrained weights (e.g., 'openai', 'laion2b_s13b_b90k')
        frozen (bool): Whether to freeze backbone weights
    """
    def __init__(
        self,
        model_name='ViT-B-32',
        pretrained='openai',  # 'openai' or 'laion2b_s13b_b90k'
        frozen=False
    ):
        super().__init__()

        if OPEN_CLIP_AVAILABLE:
            # Use open_clip for CLIP models
            # Load CLIP ViT-B/32
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device='cpu'
            )
            # Extract vision transformer
            self.model = self.model.visual
            
            # Get output dimension (ViT-B/32 has 768 dims)
            self.out_dim = self.model.output_dim if hasattr(self.model, 'output_dim') else 768
            
            print(f"[CLIP Backbone] Loaded {model_name} with pretrained={pretrained}, output dim: {self.out_dim}")
        elif TIMM_AVAILABLE:
            # Fallback to timm with a known model name
            print("Warning: Using timm fallback. Consider installing open_clip for better CLIP support.")
            # Try alternative timm model names
            timm_model_name = 'vit_base_patch32_224.augreg_in21k'
            try:
                self.model = timm.create_model(
                    timm_model_name,
                    pretrained=True,
                    num_classes=0
                )
                self.out_dim = getattr(self.model, 'num_features', 768)
                print(f"[CLIP Backbone] Loaded timm model {timm_model_name}, output dim: {self.out_dim}")
            except Exception as e:
                # Last resort: create a basic ViT
                self.model = timm.create_model(
                    'vit_base_patch32_224',
                    pretrained=True,
                    num_classes=0
                )
                self.out_dim = getattr(self.model, 'num_features', 768)
                print(f"[CLIP Backbone] Loaded fallback timm model, output dim: {self.out_dim}")
        else:
            raise ImportError("Neither open_clip nor timm is available. Please install open_clip: pip install open-clip-torch")

        # Freeze backbone if specified
        if frozen:
            self.freeze()

    def freeze(self):
        """Freeze all parameters in the backbone"""
        for param in self.model.parameters():
            param.requires_grad = False

    def unfreeze(self):
        """Unfreeze all parameters in the backbone"""
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, 3, 224, 224)

        Returns:
            features: Output tensor of shape (B, out_dim)
        """
        if OPEN_CLIP_AVAILABLE:
            # open_clip vision transformer forward
            # Returns features of shape (B, seq_len, embed_dim) or (B, embed_dim)
            features = self.model(x)
            # If features are 3D (B, seq_len, embed_dim), take the [CLS] token (first token)
            if len(features.shape) == 3:
                features = features[:, 0, :]  # Take [CLS] token
            return features
        else:
            # timm forward
            return self.model(x)


@MODELS.register_module()
class CLIPBackboneLight(nn.Module):
    """
    Lightweight CLIP alternative using smaller ViT
    For faster training/inference

    Args:
        model_name (str): timm model name (e.g., 'vit_small_patch32_224')
        pretrained (bool): Whether to load pretrained weights
    """
    def __init__(
        self,
        model_name='vit_small_patch32_224.augreg_in1k',
        pretrained=True,
        frozen=False
    ):
        super().__init__()

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0
        )

        if hasattr(self.model, 'num_features'):
            self.out_dim = self.model.num_features
        elif hasattr(self.model, 'embed_dim'):
            self.out_dim = self.model.embed_dim
        else:
            self.out_dim = 384  # Default for ViT-S

        if frozen:
            self.freeze()

        print(f"[CLIP Light] Loaded {model_name} with output dim: {self.out_dim}")

    def freeze(self):
        for param in self.model.parameters():
            param.requires_grad = False

    def unfreeze(self):
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    # Test the backbone
    model = CLIPBackbone(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output dim: {model.out_dim}")
