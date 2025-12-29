# -*- coding: utf-8 -*-
"""
GenD-lite: Lightweight deepfake detector for videos
Uses CLIP backbone with temporal pooling

Architecture:
- Shared CLIP ViT-B/32 for each frame
- Temporal pooling (mean/attention)
- MLP head for classification
"""
import torch
import torch.nn as nn

from ..builder import MODELS


@MODELS.register_module()
class GenDLite(nn.Module):
    """
    GenD-lite model for video-based deepfake detection

    Args:
        frame_encoder_cfg (dict): Config for frame encoder (CLIP)
        num_frames (int): Number of frames to process per video
        hidden_dim (int): Hidden dimension for MLP head
        dropout (float): Dropout rate
        temporal_pooling (str): Type of temporal pooling ('mean', 'max', 'attention')
    """
    def __init__(
        self,
        frame_encoder_cfg=dict(type='CLIPBackbone'),
        num_frames=8,
        hidden_dim=512,
        dropout=0.3,
        temporal_pooling='mean'
    ):
        super().__init__()

        self.num_frames = num_frames
        self.temporal_pooling = temporal_pooling

        # Build frame encoder (shared across all frames)
        self.frame_encoder = MODELS.build(frame_encoder_cfg)
        d = self.frame_encoder.out_dim

        # Temporal attention if specified
        if temporal_pooling == 'attention':
            self.temporal_attention = nn.Sequential(
                nn.Linear(d, d // 2),
                nn.Tanh(),
                nn.Linear(d // 2, 1)
            )
        else:
            self.temporal_attention = None

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        print(f"[GenD-lite] Initialized with frame encoder dim: {d}, hidden dim: {hidden_dim}")
        print(f"[GenD-lite] Temporal pooling: {temporal_pooling}, num_frames: {num_frames}")

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, T, 3, H, W)
               where T is num_frames

        Returns:
            dict with 'cls': logits of shape (B,) or (B, 1)
        """
        B, T, C, H, W = x.shape

        # Reshape to process all frames at once
        x = x.view(B * T, C, H, W)

        # Extract features for all frames
        f = self.frame_encoder(x)  # (B*T, d)

        # Reshape back to separate batch and time
        d = f.shape[-1]
        f = f.view(B, T, d)

        # Temporal pooling
        if self.temporal_pooling == 'mean':
            f_pooled = f.mean(dim=1)  # (B, d)
        elif self.temporal_pooling == 'max':
            f_pooled = f.max(dim=1)[0]  # (B, d)
        elif self.temporal_pooling == 'attention':
            # Compute attention scores
            attn_scores = self.temporal_attention(f)  # (B, T, 1)
            attn_weights = torch.softmax(attn_scores, dim=1)  # (B, T, 1)
            # Weighted sum
            f_pooled = (f * attn_weights).sum(dim=1)  # (B, d)
        else:
            raise ValueError(f"Unknown temporal pooling: {self.temporal_pooling}")

        # Classification
        logit = self.head(f_pooled).squeeze(-1)

        return {"cls": logit}


@MODELS.register_module()
class GenDLiteLight(nn.Module):
    """
    Lightweight version of GenD-lite
    Uses smaller backbone and simpler head

    Args:
        frame_encoder_cfg (dict): Config for frame encoder
        num_frames (int): Number of frames to process
        hidden_dim (int): Hidden dimension
        dropout (float): Dropout rate
    """
    def __init__(
        self,
        frame_encoder_cfg=dict(type='CLIPBackboneLight'),
        num_frames=8,
        hidden_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.num_frames = num_frames

        # Build frame encoder
        self.frame_encoder = MODELS.build(frame_encoder_cfg)
        d = self.frame_encoder.out_dim

        # Simpler classification head
        self.head = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        print(f"[GenD-lite Light] Initialized with frame encoder dim: {d}, hidden dim: {hidden_dim}")

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, T, 3, H, W)

        Returns:
            dict with 'cls': logits of shape (B,) or (B, 1)
        """
        B, T, C, H, W = x.shape

        # Process frames
        x = x.view(B * T, C, H, W)
        f = self.frame_encoder(x)

        # Mean pooling
        d = f.shape[-1]
        f = f.view(B, T, d).mean(dim=1)

        # Classification
        logit = self.head(f).squeeze(-1)

        return {"cls": logit}


@MODELS.register_module()
class GenDLiteLSTM(nn.Module):
    """
    GenD-lite with LSTM for temporal modeling

    Args:
        frame_encoder_cfg (dict): Config for frame encoder
        num_frames (int): Number of frames
        lstm_hidden_dim (int): LSTM hidden dimension
        num_lstm_layers (int): Number of LSTM layers
        hidden_dim (int): MLP hidden dimension
        dropout (float): Dropout rate
    """
    def __init__(
        self,
        frame_encoder_cfg=dict(type='CLIPBackbone'),
        num_frames=8,
        lstm_hidden_dim=256,
        num_lstm_layers=2,
        hidden_dim=512,
        dropout=0.3
    ):
        super().__init__()

        self.num_frames = num_frames

        # Build frame encoder
        self.frame_encoder = MODELS.build(frame_encoder_cfg)
        d = self.frame_encoder.out_dim

        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=d,
            hidden_size=lstm_hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0
        )

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        print(f"[GenD-lite LSTM] Initialized with LSTM hidden: {lstm_hidden_dim}, layers: {num_lstm_layers}")

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, T, 3, H, W)

        Returns:
            dict with 'cls': logits of shape (B,) or (B, 1)
        """
        B, T, C, H, W = x.shape

        # Extract frame features
        x = x.view(B * T, C, H, W)
        f = self.frame_encoder(x)

        # Reshape for LSTM
        d = f.shape[-1]
        f = f.view(B, T, d)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(f)

        # Use last hidden state
        f_temporal = h_n[-1]  # (B, lstm_hidden_dim)

        # Classification
        logit = self.head(f_temporal).squeeze(-1)

        return {"cls": logit}


if __name__ == "__main__":
    # Test GenD-lite
    print("Testing GenDLite...")
    model = GenDLite(
        frame_encoder_cfg=dict(type='CLIPBackbone', pretrained=False),
        num_frames=8,
        temporal_pooling='mean'
    )

    x = torch.randn(2, 8, 3, 224, 224)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out['cls'].shape}")
    print(f"Output: {out}")
