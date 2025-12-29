# -*- coding: utf-8 -*-
"""
Data loader for CLIP-based deepfake detection models
Separates image and video datasets
Includes face detection using RetinaFace with parallel processing
"""
import os
import numpy as np
from sklearn.model_selection import train_test_split
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
import random
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# RetinaFace 안전하게 import (조용히 import, 필요할 때만 사용)
RETINAFACE_AVAILABLE = False
try:
    from retinaface import RetinaFace
    RETINAFACE_AVAILABLE = True
except ImportError:
    pass  # 조용히 실패 (이미 전처리된 데이터는 RetinaFace 불필요)

# Thread-local storage for RetinaFace detector
_thread_local = threading.local()

def get_retinaface_detector():
    """Thread-safe RetinaFace detector getter"""
    if not hasattr(_thread_local, 'detector'):
        _thread_local.detector = None
    return _thread_local.detector


def detect_and_crop_face_retinaface(image, target_size=(224, 224), factor=1.3, confidence_threshold=0.9):
    """
    RetinaFace를 사용한 얼굴 검출 및 크롭

    Args:
        image: PIL Image or numpy array
        target_size: 출력 이미지 크기
        factor: 얼굴 영역 확대 비율 (1.3 = 30% 확대)
        confidence_threshold: 얼굴 검출 신뢰도 임계값

    Returns:
        PIL Image with face cropped, or None if no face detected
    """
    if not RETINAFACE_AVAILABLE:
        return None

    try:
        # PIL Image to numpy array
        if isinstance(image, Image.Image):
            if image.mode != 'RGB':
                image = image.convert('RGB')
            img_np = np.array(image)
        else:
            img_np = image

        # RetinaFace detection
        faces = RetinaFace.detect_faces(img_np)

        if not faces or isinstance(faces, tuple):  # No faces detected
            return None

        # Get the face with highest confidence
        best_face = None
        best_confidence = 0.0

        for key, face_data in faces.items():
            if 'score' in face_data and face_data['score'] > best_confidence:
                best_confidence = face_data['score']
                best_face = face_data

        if best_face is None or best_confidence < confidence_threshold:
            return None

        # Extract face region with margin
        facial_area = best_face['facial_area']
        x1, y1, x2, y2 = facial_area

        # Calculate expanded bounding box
        h, w = img_np.shape[:2]
        face_w = x2 - x1
        face_h = y2 - y1

        # Expand by factor
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        new_w = int(face_w * factor)
        new_h = int(face_h * factor)

        # Calculate new coordinates
        x1_new = max(0, int(center_x - new_w / 2))
        y1_new = max(0, int(center_y - new_h / 2))
        x2_new = min(w, int(center_x + new_w / 2))
        y2_new = min(h, int(center_y + new_h / 2))

        # Crop face
        face_crop = img_np[y1_new:y2_new, x1_new:x2_new]

        if face_crop.size == 0:
            return None

        # Convert to PIL and resize
        face_img = Image.fromarray(face_crop).resize(target_size, Image.BICUBIC)

        return face_img

    except Exception:
        return None


def batch_detect_faces(images, target_size=(224, 224), max_workers=4):
    """
    병렬로 여러 이미지에서 얼굴 검출

    Args:
        images: List of PIL Images or numpy arrays
        target_size: 출력 이미지 크기
        max_workers: 병렬 워커 수

    Returns:
        List of cropped face images (None if face not detected)
    """
    if not RETINAFACE_AVAILABLE:
        return [None] * len(images)

    results = [None] * len(images)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(detect_and_crop_face_retinaface, img, target_size): i
            for i, img in enumerate(images)
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception:
                results[idx] = None

    return results


def load_image_paths_and_labels(base_path):
    """
    Load image file paths and labels from the data directory structure
    이미지 전용 데이터셋 경로에서 이미지만 수집

    Args:
        base_path: 데이터 루트 경로 (예: './data_i')

    Returns:
        image_paths: List of image file paths
        image_labels: Labels for images (0=real, 1=fake)
    """
    image_paths = []
    image_labels = []

    # 이미지 전용 데이터셋 경로 설정
    image_paths_config = [
        # DFD - 비디오에서 추출한 프레임 이미지
        (os.path.join('images', 'DFD', 'DFD_manipulated_sequences', 'DFD_manipulated_sequences'), 1),
        (os.path.join('images', 'DFD', 'DFD_manipulated_sequences', 'DFD_original_sequences'), 0),
        (os.path.join('images', 'DFD', 'DFD_original_sequences', 'DFD_original_sequences'), 0),

        # kanzeus - 비디오에서 추출한 프레임 이미지
        (os.path.join('images', 'kanzeus', 'realai-video-dataset', 'versions', '1', 'ai'), 1),
        (os.path.join('images', 'kanzeus', 'realai-video-dataset', 'versions', '1', 'real'), 0),

        # FaceForensics++_C23 - 비디오에서 추출한 프레임 이미지
        (os.path.join('images', 'FaceForensics++_C23', 'original'), 0),
        (os.path.join('images', 'FaceForensics++_C23', 'Deepfakes'), 1),
        (os.path.join('images', 'FaceForensics++_C23', 'Face2Face'), 1),
        (os.path.join('images', 'FaceForensics++_C23', 'FaceSwap'), 1),
        (os.path.join('images', 'FaceForensics++_C23', 'NeuralTextures'), 1),
        (os.path.join('images', 'FaceForensics++_C23', 'FaceShifter'), 1),

        # 새로 추가된 데이터
        (os.path.join('images', 'midjourney'), 1),  # AI-generated images (fake)
        (os.path.join('images', 'ffhq'), 0),        # Real human face images
    ]

    image_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}

    for path_suffix, label in image_paths_config:
        full_dir_path = os.path.join(base_path, path_suffix)
        if not os.path.exists(full_dir_path):
            print(f"Warning: Image directory not found: {full_dir_path}")
            continue

        for root, _, files in os.walk(full_dir_path):
            for file in files:
                file_path = os.path.join(root, file)
                ext = os.path.splitext(file)[1].lower()

                if ext in image_exts:
                    image_paths.append(file_path)
                    image_labels.append(label)

    return np.array(image_paths), np.array(image_labels)


def load_video_paths_and_labels(base_path):
    """
    Load video file paths and labels from the data directory structure
    비디오 전용 데이터셋 경로에서 비디오만 수집

    Args:
        base_path: 데이터 루트 경로 (예: './data_i')

    Returns:
        video_paths: List of video file paths
        video_labels: Labels for videos (0=real, 1=fake)
    """
    video_paths = []
    video_labels = []

    # 비디오 전용 데이터셋 경로 설정
    video_paths_config = [
        # DFD - 비디오 데이터셋
        (os.path.join('videos', 'DFD', 'DFD_manipulated_sequences', 'DFD_manipulated_sequences'), 1),
        (os.path.join('videos', 'DFD', 'DFD_manipulated_sequences', 'DFD_original_sequences'), 0),
        (os.path.join('videos', 'DFD', 'DFD_original_sequences', 'DFD_original_sequences'), 0),

        # kanzeus - 비디오 데이터셋
        (os.path.join('videos', 'kanzeus', 'realai-video-dataset', 'versions', '1', 'ai'), 1),
        (os.path.join('videos', 'kanzeus', 'realai-video-dataset', 'versions', '1', 'real'), 0),

        # FaceForensics++_C23 - 비디오 데이터셋
        (os.path.join('videos', 'FaceForensics++_C23', 'original'), 0),
        (os.path.join('videos', 'FaceForensics++_C23', 'Deepfakes'), 1),
        (os.path.join('videos', 'FaceForensics++_C23', 'Face2Face'), 1),
        (os.path.join('videos', 'FaceForensics++_C23', 'FaceSwap'), 1),
        (os.path.join('videos', 'FaceForensics++_C23', 'NeuralTextures'), 1),
        (os.path.join('videos', 'FaceForensics++_C23', 'FaceShifter'), 1),
    ]

    video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

    for path_suffix, label in video_paths_config:
        full_dir_path = os.path.join(base_path, path_suffix)
        if not os.path.exists(full_dir_path):
            print(f"Warning: Video directory not found: {full_dir_path}")
            continue

        for root, _, files in os.walk(full_dir_path):
            for file in files:
                file_path = os.path.join(root, file)
                ext = os.path.splitext(file)[1].lower()

                if ext in video_exts:
                    video_paths.append(file_path)
                    video_labels.append(label)

    return np.array(video_paths), np.array(video_labels)


def load_file_paths_and_labels(base_path):
    """
    Load file paths and labels from the data directory structure
    (하위 호환성을 위한 함수 - 이미지와 비디오를 모두 수집)

    Returns:
        image_paths: List of image file paths
        video_paths: List of video file paths
        image_labels: Labels for images (0=real, 1=fake)
        video_labels: Labels for videos (0=real, 1=fake)
    """
    image_paths, image_labels = load_image_paths_and_labels(base_path)
    video_paths, video_labels = load_video_paths_and_labels(base_path)

    return image_paths, image_labels, video_paths, video_labels


def balance_dataset(paths, labels, max_ratio=1.5):
    """
    ⚠️ DEPRECATED: 데이터를 삭제하지 않습니다!
    클래스 가중치를 사용하여 불균형 문제를 해결하세요.

    이 함수는 하위 호환성을 위해 남겨두지만, 데이터를 삭제하지 않고 그대로 반환합니다.
    """
    real_count = np.sum(labels == 0)
    ai_count = np.sum(labels == 1)

    print(f"⚠️  balance_dataset() is DEPRECATED - 데이터를 삭제하지 않습니다!")
    print(f"Dataset ratio: AI/Real = {ai_count}/{real_count} = {ai_count/real_count if real_count > 0 else 'inf':.2f}")
    print(f"클래스 가중치를 사용하여 불균형을 해결합니다.")

    # 데이터를 삭제하지 않고 그대로 반환!
    return paths, labels


def augment_real_data(paths, labels, target_ratio=1.0):
    """
    Real 데이터를 빠르게 증강(복제)하여 Fake와 비슷한 개수로 맞춤
    
    Args:
        paths: 데이터 경로 배열
        labels: 라벨 배열 (0=real, 1=fake)
        target_ratio: 목표 비율 (real/fake, 기본값: 1.0 = 1:1)
    
    Returns:
        augmented_paths: 증강된 경로 배열
        augmented_labels: 증강된 라벨 배열
    """
    paths = np.array(paths)
    labels = np.array(labels)
    
    real_indices = np.where(labels == 0)[0]
    fake_indices = np.where(labels == 1)[0]
    
    real_count = len(real_indices)
    fake_count = len(fake_indices)
    
    if real_count == 0 or fake_count == 0:
        print(f"Warning: Cannot augment - Real={real_count}, Fake={fake_count}")
        return paths, labels
    
    # 목표 real 개수 계산
    target_real_count = int(fake_count * target_ratio)
    
    if target_real_count <= real_count:
        # 이미 충분한 경우 증강 불필요
        print(f"Real 데이터 증강 불필요: Real={real_count}, Fake={fake_count}, 목표={target_real_count}")
        return paths, labels
    
    # 필요한 증강 개수
    needed_count = target_real_count - real_count
    
    # Real 데이터를 복제하여 증강 (랜덤 샘플링 with replacement)
    np.random.seed(42)  # 재현성을 위해
    augmented_indices = np.random.choice(real_indices, size=needed_count, replace=True)
    
    # 원본 + 증강 데이터 합치기
    augmented_paths = np.concatenate([paths, paths[augmented_indices]])
    augmented_labels = np.concatenate([labels, labels[augmented_indices]])
    
    print(f"\n✅ Real 데이터 증강 완료:")
    print(f"   Before: Real={real_count}, Fake={fake_count}, Ratio={fake_count/real_count:.2f}:1")
    print(f"   After:  Real={len(augmented_indices) + real_count}, Fake={fake_count}, Ratio={fake_count/(len(augmented_indices) + real_count):.2f}:1")
    print(f"   증강된 Real 데이터: {needed_count}개 (복제)")
    
    return augmented_paths, augmented_labels


class ImageDataset(Dataset):
    """
    Dataset for image-based deepfake detection with RetinaFace parallel processing
    """
    def __init__(self, file_paths, labels, transform=None, target_size=224):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.target_size = target_size
        self.pbar = None
        self.first_batch_loading = False

        # Default CLIP transform if not provided
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((target_size, target_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711]
                )
            ])

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        if self.first_batch_loading and self.pbar is not None:
            self.pbar.update(1)

        path = self.file_paths[idx]
        label = self.labels[idx]

        max_retries = 3
        for retry in range(max_retries):
            try:
                # Load image
                # ⚠️ 이미 전처리된 224x224 얼굴 이미지이므로 RetinaFace 사용 안 함
                img = Image.open(path).convert('RGB')

                # Apply transform
                if self.transform:
                    img = self.transform(img)
                else:
                    img = transforms.ToTensor()(img)

                return img, torch.tensor(label, dtype=torch.long)
            except Exception:
                idx = (idx + 1) % len(self.file_paths)
                path = self.file_paths[idx]
                label = self.labels[idx]
                continue

        # Fallback
        img = torch.zeros((3, self.target_size, self.target_size))
        return img, torch.tensor(label, dtype=torch.long)


class VideoDataset(Dataset):
    """
    Dataset for video-based deepfake detection with optional RetinaFace parallel processing
    Samples K frames uniformly from each video
    """
    def __init__(self, file_paths, labels, transform=None, num_frames=8, target_size=224, max_workers=4, use_face_detection=False):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.num_frames = num_frames
        self.target_size = target_size
        self.max_workers = max_workers
        self.use_face_detection = use_face_detection and RETINAFACE_AVAILABLE
        self.pbar = None
        self.first_batch_loading = False

        # Default CLIP transform if not provided
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((target_size, target_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711]
                )
            ])

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        if self.first_batch_loading and self.pbar is not None:
            self.pbar.update(1)

        path = self.file_paths[idx]
        label = self.labels[idx]

        # Suppress OpenCV warnings
        import os
        os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'

        max_video_retries = 3
        for video_retry in range(max_video_retries):
            max_retries = 3
            for retry in range(max_retries):
                try:
                    # Load video frames
                    cap = cv2.VideoCapture(path)

                    if not cap.isOpened():
                        cap.release()
                        raise ValueError(f"Failed to open video: {path}")

                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                    if total_frames <= 0:
                        cap.release()
                        cap = cv2.VideoCapture(path)
                        ret, test_frame = cap.read()
                        cap.release()
                        if not ret:
                            raise ValueError(f"Video has no readable frames: {path}")
                        total_frames = 1

                    # Sample frames uniformly
                    if total_frames == 1:
                        frame_indices = [0]
                    else:
                        frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)

                    # Extract frames
                    raw_frames = []
                    cap = cv2.VideoCapture(path)

                    for idx_frame in frame_indices:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, idx_frame)
                        ret, frame = cap.read()

                        if not ret or frame is None:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, frame = cap.read()
                            if not ret or frame is None:
                                continue

                        # Convert BGR to RGB
                        if len(frame.shape) == 3:
                            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        else:
                            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)

                        raw_frames.append(Image.fromarray(frame))

                    cap.release()

                    if len(raw_frames) == 0:
                        raise ValueError(f"No frames extracted from: {path}")

                    # Face detection (이미 전처리된 비디오는 건너뛰기)
                    if self.use_face_detection:
                        # Parallel face detection
                        face_frames = batch_detect_faces(
                            raw_frames,
                            target_size=(self.target_size, self.target_size),
                            max_workers=self.max_workers
                        )

                        # Use detected faces or fall back to original frames
                        processed_frames = []
                        for face_img, raw_img in zip(face_frames, raw_frames):
                            if face_img is not None:
                                processed_frames.append(face_img)
                            else:
                                # Resize original frame if no face detected
                                processed_frames.append(raw_img.resize((self.target_size, self.target_size), Image.BICUBIC))

                        if len(processed_frames) == 0:
                            raise ValueError(f"No faces detected in video: {path}")
                    else:
                        # 이미 전처리된 비디오: 그냥 리사이즈만 (RetinaFace 사용 안 함)
                        processed_frames = [img.resize((self.target_size, self.target_size), Image.BICUBIC) for img in raw_frames]

                    # Apply transform to all frames
                    frames = []
                    for frame_pil in processed_frames:
                        if self.transform:
                            frame_tensor = self.transform(frame_pil)
                        else:
                            frame_tensor = transforms.ToTensor()(frame_pil)
                        frames.append(frame_tensor)

                    # Stack frames: (T, C, H, W)
                    frames = torch.stack(frames)

                    # Pad if necessary
                    if frames.shape[0] < self.num_frames:
                        padding = frames[-1:].repeat(self.num_frames - frames.shape[0], 1, 1, 1)
                        frames = torch.cat([frames, padding], dim=0)

                    return frames, torch.tensor(label, dtype=torch.long)

                except Exception as e:
                    if retry == max_retries - 1:
                        if "No faces detected" in str(e):
                            break
                        break
                    else:
                        import time
                        time.sleep(0.1)
                        continue

            # Try next video if current one failed
            if RETINAFACE_AVAILABLE:
                idx = (idx + 1) % len(self.file_paths)
                path = self.file_paths[idx]
                label = self.labels[idx]
            else:
                frames = torch.zeros((self.num_frames, 3, self.target_size, self.target_size))
                return frames, torch.tensor(label, dtype=torch.long)

        # Fallback
        frames = torch.zeros((self.num_frames, 3, self.target_size, self.target_size))
        return frames, torch.tensor(label, dtype=torch.long)


def get_image_dataloaders(base_path='./data_i', batch_size=32, num_workers=4,
                          max_ratio=1.5, target_size=224, val_split=0.15, test_split=0.15,
                          pin_memory=None, prefetch_factor=None):
    """
    Get image dataloaders for train/val/test

    Args:
        base_path: 이미지 데이터셋 루트 경로 (기본값: './data_i')

    Returns:
        train_loader, val_loader, test_loader
    """
    image_paths, image_labels = load_image_paths_and_labels(base_path)

    print(f"\n=== Image Dataset ===")
    print(f"Total images: {len(image_paths)}")
    print(f"Real (0): {np.sum(image_labels == 0)}, AI/Manipulated (1): {np.sum(image_labels == 1)}")

    image_paths, image_labels = balance_dataset(image_paths, image_labels, max_ratio)

    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, image_labels, test_size=(val_split + test_split),
        stratify=image_labels, random_state=42
    )

    val_size = val_split / (val_split + test_split)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_size),
        stratify=y_temp, random_state=42
    )

    print(f"\nBefore augmentation:")
    print(f"Train: {len(X_train)} (Real: {np.sum(y_train == 0)}, AI: {np.sum(y_train == 1)})")
    print(f"Val: {len(X_val)} (Real: {np.sum(y_val == 0)}, AI: {np.sum(y_val == 1)})")
    print(f"Test: {len(X_test)} (Real: {np.sum(y_test == 0)}, AI: {np.sum(y_test == 1)})")
    
    # Train 데이터에서만 Real 데이터 증강 (1:1 비율로 맞춤)
    X_train, y_train = augment_real_data(X_train, y_train, target_ratio=1.0)
    
    print(f"\nAfter augmentation:")
    print(f"Train: {len(X_train)} (Real: {np.sum(y_train == 0)}, AI: {np.sum(y_train == 1)})")
    print(f"Val: {len(X_val)} (Real: {np.sum(y_val == 0)}, AI: {np.sum(y_val == 1)})")
    print(f"Test: {len(X_test)} (Real: {np.sum(y_test == 0)}, AI: {np.sum(y_test == 1)})")

    train_dataset = ImageDataset(X_train, y_train, transform=None, target_size=target_size)
    val_dataset = ImageDataset(X_val, y_val, transform=None, target_size=target_size)
    test_dataset = ImageDataset(X_test, y_test, transform=None, target_size=target_size)

    # DataLoader 설정 최적화
    use_pin_memory = pin_memory if pin_memory is not None else torch.cuda.is_available()
    dataloader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': use_pin_memory
    }

    # prefetch_factor는 num_workers > 0일 때만 사용 가능
    if prefetch_factor is not None and num_workers > 0:
        dataloader_kwargs['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(train_dataset, shuffle=True, **dataloader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **dataloader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **dataloader_kwargs)

    print("\n첫 번째 배치 로딩 중...")
    train_dataset.first_batch_loading = True
    train_dataset.pbar = tqdm(total=batch_size, desc="이미지 로딩", unit="img")

    _ = next(iter(train_loader))

    train_dataset.pbar.close()
    train_dataset.first_batch_loading = False
    train_dataset.pbar = None
    print("첫 번째 배치 로딩 완료!\n")

    return train_loader, val_loader, test_loader


def get_video_dataloaders(base_path='./data_i', batch_size=16, num_workers=4,
                          num_frames=8, max_ratio=1.5, target_size=224,
                          val_split=0.15, test_split=0.15, face_detect_workers=4,
                          use_face_detection=False):
    """
    Get video dataloaders for train/val/test

    Args:
        base_path: 비디오 데이터셋 루트 경로 (기본값: './data_i')
        face_detect_workers: 얼굴 검출 병렬 워커 수
        use_face_detection: RetinaFace 얼굴 검출 사용 여부 (기본값: False, 이미 전처리된 비디오는 False)

    Returns:
        train_loader, val_loader, test_loader
    """
    video_paths, video_labels = load_video_paths_and_labels(base_path)

    print(f"\n=== Video Dataset ===")
    print(f"Total videos: {len(video_paths)}")
    print(f"Real (0): {np.sum(video_labels == 0)}, AI/Manipulated (1): {np.sum(video_labels == 1)}")

    video_paths, video_labels = balance_dataset(video_paths, video_labels, max_ratio)

    X_train, X_temp, y_train, y_temp = train_test_split(
        video_paths, video_labels, test_size=(val_split + test_split),
        stratify=video_labels, random_state=42
    )

    val_size = val_split / (val_split + test_split)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_size),
        stratify=y_temp, random_state=42
    )

    print(f"\nBefore augmentation:")
    print(f"Train: {len(X_train)} (Real: {np.sum(y_train == 0)}, AI: {np.sum(y_train == 1)})")
    print(f"Val: {len(X_val)} (Real: {np.sum(y_val == 0)}, AI: {np.sum(y_val == 1)})")
    print(f"Test: {len(X_test)} (Real: {np.sum(y_test == 0)}, AI: {np.sum(y_test == 1)})")

    # Train 데이터에서만 Real 데이터 증강 (1:1 비율로 맞춤)
    X_train, y_train = augment_real_data(X_train, y_train, target_ratio=1.0)

    print(f"\nAfter augmentation:")
    print(f"Train: {len(X_train)} (Real: {np.sum(y_train == 0)}, AI: {np.sum(y_train == 1)})")
    print(f"Val: {len(X_val)} (Real: {np.sum(y_val == 0)}, AI: {np.sum(y_val == 1)})")
    print(f"Test: {len(X_test)} (Real: {np.sum(y_test == 0)}, AI: {np.sum(y_test == 1)})")

    train_dataset = VideoDataset(X_train, y_train, transform=None,
                                num_frames=num_frames, target_size=target_size,
                                max_workers=face_detect_workers, use_face_detection=use_face_detection)
    val_dataset = VideoDataset(X_val, y_val, transform=None,
                              num_frames=num_frames, target_size=target_size,
                              max_workers=face_detect_workers, use_face_detection=use_face_detection)
    test_dataset = VideoDataset(X_test, y_test, transform=None,
                               num_frames=num_frames, target_size=target_size,
                               max_workers=face_detect_workers, use_face_detection=use_face_detection)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )

    print("\n첫 번째 배치 로딩 중...")
    train_dataset.first_batch_loading = True
    train_dataset.pbar = tqdm(total=batch_size, desc="비디오 로딩", unit="video")

    _ = next(iter(train_loader))

    train_dataset.pbar.close()
    train_dataset.first_batch_loading = False
    train_dataset.pbar = None
    print("첫 번째 배치 로딩 완료!\n")

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataloaders
    print("Testing image dataloader...")
    img_train, img_val, img_test = get_image_dataloaders(
        base_path='./data_i', batch_size=4, num_workers=0
    )

    print("\nTesting video dataloader...")
    vid_train, vid_val, vid_test = get_video_dataloaders(
        base_path='./data_i', batch_size=2, num_workers=0, num_frames=8
    )

    # Test a batch
    print("\nTesting image batch...")
    img_batch, img_labels = next(iter(img_train))
    print(f"Image batch shape: {img_batch.shape}, labels: {img_labels}")

    print("\nTesting video batch...")
    vid_batch, vid_labels = next(iter(vid_train))
    print(f"Video batch shape: {vid_batch.shape}, labels: {vid_labels}")
