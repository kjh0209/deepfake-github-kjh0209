# -*- coding: utf-8 -*-
"""
Training script for GenD-lite (video-based deepfake detection)
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

# Add project root to path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from configs.get_config import load_config
from models import builder
from data_loader import get_video_dataloaders


def calculate_metrics(y_true, y_pred, y_proba=None):
    """Calculate classification metrics"""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    
    metrics = {
        'accuracy': acc,
        'macro_f1': f1,
        'precision': precision,
        'recall': recall
    }
    
    return metrics


def find_best_threshold(y_true, y_proba):
    """Find best threshold for binary classification using MacroF1"""
    best_threshold = 0.5
    best_f1 = 0.0
    
    thresholds = np.arange(0.1, 0.9, 0.05)
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, average='macro')
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1


def train_epoch(model, train_loader, criterion, optimizer, device, grad_clip=1.0):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(train_loader, desc='Training', unit='batch',
                dynamic_ncols=True, leave=True, position=0)
    for videos, labels in pbar:
        # videos: (B, T, C, H, W)
        videos = videos.to(device)
        labels = labels.to(device).float()
        
        # Forward pass
        outputs = model(videos)
        logits = outputs['cls']
        
        # Loss
        loss = criterion(logits, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        # GPU 메모리 정리 (매 배치마다)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        
        # Metrics
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy().astype(int))
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    metrics = calculate_metrics(all_labels, all_preds)
    
    return avg_loss, metrics


@torch.no_grad()
def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probas = []
    
    for videos, labels in tqdm(val_loader, desc='Validation', unit='batch',
                                dynamic_ncols=True, leave=True, position=0):
        # videos: (B, T, C, H, W)
        videos = videos.to(device)
        labels = labels.to(device).float()
        
        # Forward pass
        outputs = model(videos)
        logits = outputs['cls']
        
        # Loss
        loss = criterion(logits, labels)
        total_loss += loss.item()
        
        # Metrics
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy().astype(int))
        all_probas.extend(probs)
        
        # GPU 메모리 정리 (매 배치마다)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    
    avg_loss = total_loss / len(val_loader)
    metrics = calculate_metrics(all_labels, all_preds, all_probas)
    
    # Find best threshold
    best_threshold, best_f1 = find_best_threshold(all_labels, all_probas)
    metrics['best_threshold'] = best_threshold
    metrics['best_f1'] = best_f1
    
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser(description='Train GenD-lite')
    parser.add_argument('--config', type=str, default='configs/gend_lite_clip.yaml',
                       help='Path to config file')
    parser.add_argument('--data_path', type=str, default='./data_i',
                       help='Path to data directory')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID to use')
    args = parser.parse_args()

    # CUDA 환경 변수 설정 (CUDA 초기화 오류 방지)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    # Load config
    cfg = load_config(args.config)

    # Set device
    if torch.cuda.is_available():
        device = torch.device('cuda:0')  # CUDA_VISIBLE_DEVICES로 이미 설정됨
        print(f"Using device: cuda:0 (GPU {args.gpu})")
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU Memory: {gpu_memory_gb:.2f} GB")
        
        # GPU 메모리 캐시 정리
        torch.cuda.empty_cache()
        print(f"GPU 메모리 캐시 정리 완료")
    else:
        device = torch.device('cpu')
        print(f"Using device: CPU (CUDA not available)")
    
    # Set random seed
    if hasattr(cfg, 'SEED'):
        np.random.seed(cfg.SEED)
        torch.manual_seed(cfg.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(cfg.SEED)
    
    # Create save directory
    save_dir = Path(cfg.LOG.SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Build model
    print("Building model...")
    model = builder.build_model(cfg.MODEL, builder.MODELS)
    model = model.to(device)
    
    # Resume from checkpoint if provided
    start_epoch = 0
    best_f1 = 0.0
    if args.resume and Path(args.resume).exists():
        print(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch']
        best_f1 = checkpoint.get('best_f1', 0.0)
        print(f"Resumed from epoch {start_epoch}, best F1: {best_f1:.4f}")
    
    # Data loaders
    print("Loading data...")

    # DataLoader 워커 수 최적화
    cpu_count = os.cpu_count() or 4
    if torch.cuda.is_available():
        # GPU 사용 시: CPU의 25% 사용 (최소 2, 최대 4)
        num_workers = max(2, min(cpu_count // 4, 4))
    else:
        # CPU만 사용 시: Windows는 0, Linux/Mac은 4
        num_workers = 0 if sys.platform == 'win32' else 4

    # 얼굴 검출 병렬 워커 수 자동 설정
    face_detect_workers = min(cpu_count // 2, 8)

    print(f"CPU cores: {cpu_count}")
    print(f"DataLoader workers: {num_workers}")
    print(f"Face detection workers: {face_detect_workers}")
    print(f"⚠️  이미 전처리된 비디오 사용 - RetinaFace 얼굴 검출 비활성화 (메모리 절약)")

    # GPU 메모리 최적화: 배치 크기 자동 조정
    original_batch_size = cfg.TRAIN.BATCH_SIZE
    if torch.cuda.is_available():
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if gpu_memory_gb < 12:  # 12GB 미만 GPU
            # 배치 크기를 절반으로 줄임
            adjusted_batch_size = max(2, original_batch_size // 2)
            if adjusted_batch_size != original_batch_size:
                print(f"⚠️  GPU 메모리 부족 감지 ({gpu_memory_gb:.2f}GB) - 배치 크기 조정: {original_batch_size} -> {adjusted_batch_size}")
                cfg.TRAIN.BATCH_SIZE = adjusted_batch_size

    train_loader, val_loader, test_loader = get_video_dataloaders(
        base_path=args.data_path,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        num_workers=num_workers,
        num_frames=cfg.MODEL.num_frames,
        target_size=cfg.DATASET.IMAGE_SIZE[0],
        face_detect_workers=face_detect_workers,
        use_face_detection=False  # 이미 전처리된 비디오는 RetinaFace 사용 안 함
    )
    print(f"Data loaders created successfully")

    # 클래스 분포 확인 (데이터 증강 후)
    from collections import Counter
    train_labels = []
    for _, label in train_loader.dataset:
        train_labels.append(label.item())

    class_counts = Counter(train_labels)

    print(f"\n클래스 분포 (증강 후): Real={class_counts.get(0, 0)}, AI={class_counts.get(1, 0)}")
    ratio = class_counts.get(1, 1) / class_counts.get(0, 1) if class_counts.get(0, 0) > 0 else float('inf')
    print(f"클래스 비율 (AI/Real): {ratio:.2f}:1")

    if abs(ratio - 1.0) > 0.1:
        print(f"⚠️  Warning: 클래스 불균형이 여전히 존재합니다 (목표: 1:1)")
    else:
        print(f"✅ 클래스 균형이 잘 맞춰졌습니다 (거의 1:1)")

    # Loss function (가중치 없이 사용 - 데이터 증강으로 균형 맞춤)
    criterion = nn.BCEWithLogitsLoss()
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.TRAIN.OPTIMIZER.lr,
        weight_decay=cfg.TRAIN.OPTIMIZER.weight_decay
    )
    
    # Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg.TRAIN.NUM_EPOCHS,
        eta_min=cfg.TRAIN.SCHEDULER.eta_min
    )
    
    # Training loop
    print("\nStarting training...")
    print(f"Total epochs: {cfg.TRAIN.NUM_EPOCHS}")
    print(f"Train batches per epoch: {len(train_loader)}")
    print(f"Validation batches per epoch: {len(val_loader)}")
    print(f"Batch size: {cfg.TRAIN.BATCH_SIZE}")
    print("Note: First batch may take longer (data loading + face detection)\n")

    patience = cfg.TRAIN.EARLY_STOPPING.patience
    patience_counter = 0
    
    for epoch in range(start_epoch, cfg.TRAIN.NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{cfg.TRAIN.NUM_EPOCHS}")
        
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip=cfg.TRAIN.GRAD_CLIP
        )
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step()
        
        # Print metrics
        print(f"Train - Loss: {train_loss:.4f}, Acc: {train_metrics['accuracy']:.4f}, "
              f"F1: {train_metrics['macro_f1']:.4f}")
        print(f"Val - Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['macro_f1']:.4f}, Best Threshold: {val_metrics['best_threshold']:.4f}")

        # Save checkpoint every epoch
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_f1': best_f1,
            'val_f1': val_metrics['best_f1'],
            'best_threshold': val_metrics['best_threshold'],
            'config': cfg
        }

        # Save last checkpoint (매 에포크마다 덮어쓰기)
        last_checkpoint_path = save_dir / 'last_checkpoint.pth'
        torch.save(checkpoint, last_checkpoint_path)
        print(f"Saved checkpoint: {last_checkpoint_path}")

        # Save epoch checkpoint (모든 에포크 보관)
        epoch_checkpoint_path = save_dir / f'checkpoint_epoch_{epoch + 1:03d}.pth'
        torch.save(checkpoint, epoch_checkpoint_path)
        print(f"Saved epoch checkpoint: {epoch_checkpoint_path}")

        # Save best model
        current_f1 = val_metrics['best_f1']
        if current_f1 > best_f1:
            best_f1 = current_f1
            patience_counter = 0

            # Update best_f1 in checkpoint
            checkpoint['best_f1'] = best_f1

            best_model_path = save_dir / cfg.LOG.CHECKPOINT_NAME
            torch.save(checkpoint, best_model_path)
            print(f"✅ NEW BEST! Saved to {best_model_path} (F1: {best_f1:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement (patience: {patience_counter}/{patience})")
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
    
    print(f"\nTraining completed. Best F1: {best_f1:.4f}")
    print(f"Best threshold: {val_metrics['best_threshold']:.4f}")


if __name__ == '__main__':
    main()

