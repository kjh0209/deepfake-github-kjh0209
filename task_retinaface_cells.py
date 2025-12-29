# ========================================
# task.ipynb에서 교체할 셀들
# RetinaFace 병렬 처리 버전
# ========================================

# ===========================================
# 셀 8: 라이브러리 설치 (dlib 대신 RetinaFace)
# ===========================================
CELL_8_INSTALL = """
# 필수 라이브러리 설치 (CLIP 기반 모델용 + RetinaFace 얼굴 검출)
# 안정적인 순서로 설치
!pip install -U numpy==1.26.4
!pip install -U torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
!pip install opencv-python==4.10.0.82
!pip install scikit-learn==1.3.2 scipy==1.11.4
!pip install timm
!pip install pyyaml
!pip install pathlib

# RetinaFace 설치 (고속 병렬 얼굴 검출)
!pip install retina-face || echo "[warn] retina-face 설치 실패 - 얼굴 검출 기능 제한될 수 있음"

# 프로젝트 requirements 설치 (있는 경우)
!pip install -r requirements.txt || echo "[info] requirements.txt 없음"
"""

# ===========================================
# 셀 15: 라이브러리 import 및 얼굴 검출 함수 (RetinaFace 버전)
# ===========================================
CELL_15_IMPORTS = """
## 필요 라이브러리 import
import os
import sys
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import csv
import torch
from torchvision import transforms
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# RetinaFace 안전하게 import (없어도 계속 진행)
try:
    from retinaface import RetinaFace
    RETINAFACE_AVAILABLE = True
    print("[INFO] RetinaFace 사용 가능 - 고속 병렬 얼굴 검출 활성화")
except ImportError:
    RETINAFACE_AVAILABLE = False
    print("[WARN] RetinaFace 사용 불가 - 얼굴 검출 비활성화, 전체 이미지 사용")
    print("[INFO] 설치 방법: pip install retina-face")

# 프로젝트 경로 추가
project_root = Path.cwd()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 추론 환경 경로 설정
test_dataset_path = Path("./data")
output_csv_path = Path("submission.csv")

# 파일 확장자 정의
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# CLIP 정규화 transform
clip_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711]
    )
])

# RetinaFace 얼굴 검출 유틸리티 함수
def detect_and_crop_face_retinaface(image, target_size=(224, 224), factor=1.3, confidence_threshold=0.9):
    \"\"\"
    RetinaFace를 사용한 얼굴 검출 및 크롭

    Args:
        image: PIL Image or numpy array
        target_size: 출력 이미지 크기
        factor: 얼굴 영역 확대 비율 (1.3 = 30% 확대)
        confidence_threshold: 얼굴 검출 신뢰도 임계값

    Returns:
        PIL Image with face cropped, or None if no face detected
    \"\"\"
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

        for _, face_data in faces.items():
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
    \"\"\"
    병렬로 여러 이미지에서 얼굴 검출

    Args:
        images: List of PIL Images or numpy arrays
        target_size: 출력 이미지 크기
        max_workers: 병렬 워커 수

    Returns:
        List of cropped face images (None if face not detected)
    \"\"\"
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


print(f"[INFO] 라이브러리 로드 완료 (RetinaFace: {'활성화' if RETINAFACE_AVAILABLE else '비활성화'})")
"""

# ===========================================
# 셀 20: 추론 함수 정의 (RetinaFace 병렬 처리 버전)
# ===========================================
CELL_20_INFERENCE = """
# 추론 함수 정의

def is_image(path):
    \"\"\"파일이 이미지인지 확인\"\"\"
    return path.suffix.lower() in IMAGE_EXTS

def is_video(path):
    \"\"\"파일이 비디오인지 확인\"\"\"
    return path.suffix.lower() in VIDEO_EXTS

@torch.no_grad()
def predict_one_image(path: Path) -> int:
    \"\"\"이미지 파일 추론 (RetinaFace 얼굴 검출 포함)\"\"\"
    try:
        img = Image.open(path).convert("RGB")

        # RetinaFace로 얼굴 검출 시도
        if RETINAFACE_AVAILABLE:
            face_img = detect_and_crop_face_retinaface(img, target_size=(224, 224))
            if face_img is not None:
                img = face_img  # 얼굴이 검출되면 얼굴 이미지 사용
            # 얼굴이 검출되지 않으면 전체 이미지 사용

        x = clip_transform(img).unsqueeze(0).to(DEVICE)
        out = img_model(x)["cls"]
        prob = torch.sigmoid(out).item()
        return int(prob >= IMG_THRESHOLD)
    except Exception as e:
        print(f"[ERR] Image {path.name}: {e}")
        return 0

@torch.no_grad()
def predict_one_video(path: Path, max_workers=4) -> int:
    \"\"\"비디오 파일 추론 (RetinaFace 병렬 얼굴 검출 포함)\"\"\"
    try:
        cap = cv2.VideoCapture(str(path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 균등하게 프레임 샘플링
        if total_frames > 0:
            frame_indices = np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int)
        else:
            frame_indices = range(NUM_FRAMES)

        # 프레임 추출
        raw_frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break

            # BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_frames.append(Image.fromarray(frame_rgb))

        cap.release()

        if len(raw_frames) == 0:
            return 0

        # 병렬 얼굴 검출
        processed_frames = []
        if RETINAFACE_AVAILABLE:
            face_frames = batch_detect_faces(raw_frames, target_size=(224, 224), max_workers=max_workers)

            # 얼굴이 검출된 프레임 사용, 없으면 원본 프레임 사용
            for face_img, raw_img in zip(face_frames, raw_frames):
                if face_img is not None:
                    processed_frames.append(face_img)
                else:
                    # 얼굴이 없으면 원본 프레임 리사이즈
                    processed_frames.append(raw_img.resize((224, 224), Image.BICUBIC))
        else:
            # RetinaFace 없으면 전체 프레임 사용
            processed_frames = [img.resize((224, 224), Image.BICUBIC) for img in raw_frames]

        # 프레임을 텐서로 변환
        xs = []
        for f in processed_frames:
            xs.append(clip_transform(f))
        x = torch.stack(xs, dim=0)[None].to(DEVICE)  # (1, T, 3, 224, 224)

        # 추론
        out = vid_model(x)["cls"]
        prob = torch.sigmoid(out).item()
        return int(prob >= VID_THRESHOLD)
    except Exception as e:
        print(f"[ERR] Video {path.name}: {e}")
        return 0

print("[INFO] 추론 함수 정의 완료 (RetinaFace 병렬 얼굴 검출 통합)")
"""

if __name__ == "__main__":
    print("=" * 60)
    print("task.ipynb에서 교체할 셀 코드")
    print("=" * 60)
    print("\n[셀 8] 라이브러리 설치:")
    print(CELL_8_INSTALL)
    print("\n[셀 15] Import 및 얼굴 검출 함수:")
    print(CELL_15_IMPORTS)
    print("\n[셀 20] 추론 함수:")
    print(CELL_20_INFERENCE)
