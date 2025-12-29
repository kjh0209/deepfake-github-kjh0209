# -*- coding: utf-8 -*-
"""
중앙 크롭 기반 이미지 전처리 (Midjourney, FFHQ 등 얼굴 중앙 정렬 이미지용)
RetinaFace 없이 빠르게 처리
"""
import argparse
import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count


def center_crop_and_resize(image, crop_ratio=0.8, target_size=(224, 224)):
    """
    이미지 중앙을 crop_ratio만큼 크롭한 후 target_size로 리사이즈

    Args:
        image: PIL Image
        crop_ratio: 크롭할 비율 (0.8 = 가로/세로 각 80% 영역)
        target_size: 최종 출력 크기

    Returns:
        PIL Image (cropped and resized)
    """
    width, height = image.size

    # 크롭할 영역 계산 (중앙 80%)
    crop_width = int(width * crop_ratio)
    crop_height = int(height * crop_ratio)

    # 중앙 좌표 계산
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    right = left + crop_width
    bottom = top + crop_height

    # 크롭
    cropped = image.crop((left, top, right, bottom))

    # 리사이즈
    resized = cropped.resize(target_size, Image.BICUBIC)

    return resized


def check_image_size(image_path):
    """이미지 크기 확인"""
    try:
        img = Image.open(image_path)
        return img.size  # (width, height)
    except Exception:
        return None


def process_single_image(image_path, target_size=(224, 224), crop_ratio=0.8, dry_run=False):
    """
    단일 이미지 처리 (병렬 처리용)

    Args:
        image_path: 이미지 파일 경로
        target_size: 목표 크기
        crop_ratio: 중앙 크롭 비율 (0.8 = 80%)
        dry_run: True면 실제로 파일을 수정하지 않음

    Returns:
        (status, info) 튜플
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
        return ('skipped', {'path': str(image_path), 'size': size})

    # 중앙 크롭 및 리사이즈
    try:
        img = Image.open(image_path).convert('RGB')
        processed_img = center_crop_and_resize(img, crop_ratio=crop_ratio, target_size=target_size)

        # 파일 저장
        if not dry_run:
            processed_img.save(image_path, quality=95)

        return ('processed', {
            'path': str(image_path),
            'original_size': size,
            'new_size': target_size
        })

    except Exception as e:
        return ('error', {'path': str(image_path), 'reason': str(e)})


def process_directory(base_path, target_size=(224, 224), crop_ratio=0.8, dry_run=False, max_workers=None):
    """
    디렉토리 내 모든 이미지 처리

    Args:
        base_path: 처리할 디렉토리 경로
        target_size: 목표 크기
        crop_ratio: 중앙 크롭 비율
        dry_run: True면 시뮬레이션만
        max_workers: 병렬 워커 수
    """
    base_path = Path(base_path)

    # 워커 수 자동 설정
    if max_workers is None:
        max_workers = min(cpu_count(), 8)

    # 이미지 파일 수집
    image_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    image_paths = []

    for root, _, files in os.walk(base_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_exts:
                image_paths.append(os.path.join(root, file))

    print(f"\n{'='*60}")
    print(f"[INFO] 처리 대상 경로: {base_path}")
    print(f"[INFO] 총 {len(image_paths)}개의 이미지 파일 발견")
    print(f"[INFO] 목표 크기: {target_size}")
    print(f"[INFO] 중앙 크롭 비율: {crop_ratio*100:.0f}%")
    print(f"[INFO] 병렬 워커 수: {max_workers}")
    print(f"[INFO] Dry run: {dry_run}")
    print(f"{'='*60}\n")

    if len(image_paths) == 0:
        print("[WARN] 처리할 이미지가 없습니다!")
        return

    # 통계 변수
    total_checked = 0
    total_processed = 0
    total_skipped = 0
    total_errors = 0

    # 병렬 처리
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_single_image,
                img_path,
                target_size,
                crop_ratio,
                dry_run
            ): img_path
            for img_path in image_paths
        }

        # 진행 상황 표시
        with tqdm(total=len(image_paths), desc="이미지 처리", unit="img") as pbar:
            for future in as_completed(futures):
                try:
                    status, info = future.result()
                    total_checked += 1

                    if status == 'processed':
                        total_processed += 1
                    elif status == 'skipped':
                        total_skipped += 1
                    elif status == 'error':
                        total_errors += 1

                    pbar.update(1)

                except Exception as e:
                    total_errors += 1
                    pbar.update(1)

    # 결과 출력
    print(f"\n{'='*60}")
    print("처리 완료!")
    print(f"총 확인된 이미지: {total_checked}")
    print(f"중앙 크롭 처리: {total_processed}")
    print(f"스킵됨 (이미 224x224): {total_skipped}")
    print(f"에러: {total_errors}")
    print(f"최종 유효 이미지: {total_checked - total_errors}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='중앙 크롭 기반 이미지 전처리 (Midjourney, FFHQ 등)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # Dry run (시뮬레이션)
  python preprocess_images_center_crop.py --data_path ./data_i/images/midjourney --dry_run

  # 실제 처리 (기본 크롭 비율 80%)
  python preprocess_images_center_crop.py --data_path ./data_i/images/midjourney

  # 크롭 비율 변경 (70%)
  python preprocess_images_center_crop.py --data_path ./data_i/images/ffhq --crop_ratio 0.7

  # 병렬 워커 수 지정
  python preprocess_images_center_crop.py --data_path ./data_i/images/midjourney --max_workers 16
        """
    )

    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='처리할 이미지 디렉토리 경로'
    )

    parser.add_argument(
        '--target_size',
        type=int,
        nargs=2,
        default=[224, 224],
        help='목표 이미지 크기 (width height), 기본값: 224 224'
    )

    parser.add_argument(
        '--crop_ratio',
        type=float,
        default=0.8,
        help='중앙 크롭 비율 (0.8 = 80%%), 기본값: 0.8'
    )

    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='실제로 파일을 수정하지 않고 시뮬레이션만 실행'
    )

    parser.add_argument(
        '--max_workers',
        type=int,
        default=None,
        help='병렬 처리 워커 수 (기본: CPU 코어 수, 최대 8)'
    )

    args = parser.parse_args()

    # Dry run 확인
    if not args.dry_run:
        print(f"\n경고: {args.data_path}의 이미지 파일들이 수정됩니다.")
        response = input("계속하시겠습니까? (yes/no): ").strip().lower()
        if response not in ['yes', 'y']:
            print("취소되었습니다.")
            exit(0)

    # 처리 실행
    process_directory(
        base_path=args.data_path,
        target_size=tuple(args.target_size),
        crop_ratio=args.crop_ratio,
        dry_run=args.dry_run,
        max_workers=args.max_workers
    )
