# -*- coding: utf-8 -*-
"""
이미지 전처리 스크립트: 224x224가 아닌 이미지만 RetinaFace로 얼굴 크롭
"""
import os
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
import argparse

# RetinaFace import
try:
    from retinaface import RetinaFace
    RETINAFACE_AVAILABLE = True
except ImportError:
    RETINAFACE_AVAILABLE = False
    print("[ERROR] RetinaFace가 설치되지 않았습니다.")
    print("[INFO] 설치 방법: pip install retina-face")
    exit(1)


def detect_and_crop_face_retinaface(image, target_size=(224, 224), factor=1.3, confidence_threshold=0.5):
    """
    RetinaFace를 사용한 얼굴 검출 및 크롭
    """
    try:
        if isinstance(image, Image.Image):
            if image.mode != 'RGB':
                image = image.convert('RGB')
            img_np = np.array(image)
        else:
            img_np = image

        faces = RetinaFace.detect_faces(img_np)

        if not faces or isinstance(faces, tuple):
            return None

        # 가장 신뢰도 높은 얼굴 선택
        best_face = None
        best_confidence = 0.0

        for _, face_data in faces.items():
            if 'score' in face_data and face_data['score'] > best_confidence:
                best_confidence = face_data['score']
                best_face = face_data

        if best_face is None or best_confidence < confidence_threshold:
            return None

        # 얼굴 영역 추출
        facial_area = best_face['facial_area']
        x1, y1, x2, y2 = facial_area

        h, w = img_np.shape[:2]
        face_w = x2 - x1
        face_h = y2 - y1

        # 확대
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        new_w = int(face_w * factor)
        new_h = int(face_h * factor)

        x1_new = max(0, int(center_x - new_w / 2))
        y1_new = max(0, int(center_y - new_h / 2))
        x2_new = min(w, int(center_x + new_w / 2))
        y2_new = min(h, int(center_y + new_h / 2))

        face_crop = img_np[y1_new:y2_new, x1_new:x2_new]

        if face_crop.size == 0:
            return None

        face_img = Image.fromarray(face_crop).resize(target_size, Image.BICUBIC)
        return face_img

    except Exception:
        return None


def check_image_size(image_path):
    """이미지 크기 확인"""
    try:
        img = Image.open(image_path)
        return img.size  # (width, height)
    except Exception:
        return None


def process_single_image(image_path, target_size=(224, 224), dry_run=False):
    """
    단일 이미지 처리 (병렬 처리용)

    Args:
        image_path: 이미지 파일 경로
        target_size: 목표 크기
        dry_run: True면 실제로 파일을 수정하지 않음

    Returns:
        (status, info) 튜플
        status: 'processed', 'skipped', 'deleted', 'error'
        info: 처리 정보 딕셔너리
    """
    image_path = Path(image_path)

    if not image_path.exists():
        return ('error', {'path': str(image_path), 'reason': 'file not found'})

    # 이미지 크기 확인
    size = check_image_size(image_path)
    if size is None:
        return ('error', {'path': str(image_path), 'reason': 'cannot read image'})

    # 이미 224x224이면 스킵
    if size == target_size:
        return ('skipped', {'path': str(image_path), 'size': size, 'reason': 'already correct size'})

    # 얼굴 크롭 필요
    try:
        img = Image.open(image_path).convert('RGB')

        # RetinaFace로 얼굴 검출 및 크롭 시도
        face_img = detect_and_crop_face_retinaface(img, target_size=target_size, confidence_threshold=0.3)

        if face_img is None:
            # ⚠️ 얼굴 검출 실패 시: 삭제하지 말고 원본을 리사이즈!
            # 이미 얼굴만 있는 이미지거나, 측면 얼굴일 수 있음
            face_img = img.resize(target_size, Image.BICUBIC)
            result_status = 'resized_no_face'
        else:
            result_status = 'processed'

        # 파일 교체
        if not dry_run:
            face_img.save(image_path, quality=95)

        return (result_status, {
            'path': str(image_path),
            'original_size': size,
            'new_size': target_size
        })

    except Exception as e:
        return ('error', {'path': str(image_path), 'reason': str(e)})


def process_image_dataset(base_path, target_size=(224, 224), dry_run=False, max_workers=None):
    """
    이미지 데이터셋 병렬 처리: 224x224가 아닌 이미지만 얼굴 크롭

    Args:
        base_path: 데이터 루트 경로 (./data_i 또는 ./data_i/images 또는 특정 폴더)
        target_size: 목표 크기
        dry_run: True면 시뮬레이션만
        max_workers: 병렬 처리 워커 수 (None이면 자동)
    """
    # 워커 수 자동 설정
    if max_workers is None:
        max_workers = min(cpu_count(), 8)

    # 경로가 data_i인 경우 load_image_paths_and_labels 사용
    # 그렇지 않으면 직접 경로에서 이미지 수집
    base_path_obj = Path(base_path)

    if base_path_obj.name == 'data_i' or (base_path_obj / 'images').exists() or (base_path_obj / 'midjourney').exists() or (base_path_obj / 'ffhq').exists():
        # data_i 루트 경로인 경우 data_loader 사용
        try:
            from data_loader import load_image_paths_and_labels
            image_paths, image_labels = load_image_paths_and_labels(base_path)
        except:
            # data_loader를 사용할 수 없으면 직접 수집
            image_paths = collect_images_from_path(base_path)
            image_labels = None
    else:
        # 특정 폴더 경로인 경우 직접 수집
        image_paths = collect_images_from_path(base_path)
        image_labels = None

    # 실제 처리 실행
    process_image_dataset_continued(image_paths, target_size, dry_run, max_workers)


def collect_images_from_path(base_path):
    """특정 경로에서 모든 이미지 파일 수집"""
    image_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    image_paths = []

    for root, _, files in os.walk(base_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_exts:
                image_paths.append(os.path.join(root, file))

    return image_paths


def process_image_dataset_continued(image_paths, target_size=(224, 224), dry_run=False, max_workers=8):
    """이미지 경로 리스트를 실제로 처리하는 내부 함수"""
    print(f"[INFO] 총 {len(image_paths)}개의 이미지 파일 발견")
    print(f"[INFO] 목표 크기: {target_size}")
    print(f"[INFO] 병렬 워커 수: {max_workers}")
    print(f"[INFO] Dry run: {dry_run}")
    print("-" * 60)

    total_checked = 0
    total_processed = 0
    total_resized_no_face = 0
    total_skipped = 0
    total_deleted = 0
    total_errors = 0

    # 병렬 처리
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 모든 이미지 제출
        futures = {
            executor.submit(
                process_single_image,
                img_path,
                target_size,
                dry_run
            ): img_path
            for img_path in image_paths
        }

        # 진행 상황 표시
        with tqdm(total=len(image_paths), desc="이미지 처리", unit="image") as pbar:
            for future in as_completed(futures):
                try:
                    status, info = future.result()
                    total_checked += 1

                    if status == 'processed':
                        total_processed += 1
                    elif status == 'resized_no_face':
                        total_resized_no_face += 1
                    elif status == 'skipped':
                        total_skipped += 1
                    elif status == 'deleted':
                        total_deleted += 1
                    elif status == 'error':
                        total_errors += 1

                    pbar.update(1)

                except Exception as e:
                    total_errors += 1
                    pbar.update(1)

    print("\n" + "=" * 60)
    print("처리 완료!")
    print(f"총 확인된 이미지: {total_checked}")
    print(f"얼굴 크롭 성공: {total_processed}")
    print(f"얼굴 없음 (리사이즈만): {total_resized_no_face}")
    print(f"스킵됨 (이미 224x224): {total_skipped}")
    print(f"삭제됨: {total_deleted}")
    print(f"에러: {total_errors}")
    print(f"최종 유효 이미지: {total_checked - total_deleted - total_errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="이미지 데이터셋 전처리: 224x224가 아닌 이미지만 얼굴 크롭"
    )
    parser.add_argument("--data_path", type=str, default="./data_i/images",
                        help="이미지 데이터 경로")
    parser.add_argument("--target_size", type=int, nargs=2, default=[224, 224],
                        help="목표 이미지 크기 (기본 224 224)")
    parser.add_argument("--max_workers", type=int, default=None,
                        help="병렬 처리 워커 수 (기본값: CPU 코어 수, 최대 8)")
    parser.add_argument("--dry_run", action="store_true",
                        help="실제로 파일을 수정하지 않고 정보만 출력")

    args = parser.parse_args()

    # 확인
    if not args.dry_run:
        response = input(f"\n경고: {args.data_path}의 이미지 파일들이 수정/삭제될 수 있습니다.\n"
                        f"계속하시겠습니까? (yes/no): ")
        if response.lower() != 'yes':
            print("취소되었습니다.")
            exit(0)

    process_image_dataset(
        base_path=args.data_path,
        target_size=tuple(args.target_size),
        dry_run=args.dry_run,
        max_workers=args.max_workers
    )
