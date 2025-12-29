# -*- coding: utf-8 -*-
"""
224x224가 아닌 이미지 파일을 찾아서 삭제하는 스크립트
"""
import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


def check_and_remove_image(file_path, target_size=(224, 224), dry_run=False):
    """
    이미지 파일이 target_size가 아니면 삭제
    
    Args:
        file_path: 이미지 파일 경로
        target_size: 목표 크기 (기본값: (224, 224))
        dry_run: True면 실제로 삭제하지 않고 시뮬레이션만
    
    Returns:
        ('deleted', file_path) - 삭제됨
        ('kept', file_path) - 유지됨
        ('error', file_path, error_msg) - 에러
    """
    try:
        img = Image.open(file_path)
        width, height = img.size
        
        if width != target_size[0] or height != target_size[1]:
            # 크기가 맞지 않으면 삭제
            if not dry_run:
                os.remove(file_path)
            return ('deleted', file_path)
        else:
            # 크기가 맞으면 유지
            return ('kept', file_path)
    
    except Exception as e:
        return ('error', file_path, str(e))


def cleanup_images(base_path, target_size=(224, 224), max_workers=4, dry_run=False):
    """
    디렉토리 내의 모든 이미지 파일을 확인하여 target_size가 아닌 파일 삭제
    
    Args:
        base_path: 처리할 디렉토리 경로
        target_size: 목표 크기 (기본값: (224, 224))
        max_workers: 병렬 처리 워커 수
        dry_run: True면 실제로 삭제하지 않고 시뮬레이션만
    """
    base_path = Path(base_path)
    
    # 이미지 파일 수집
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    image_files = []
    
    print(f"\n[INFO] 파일 수집 중: {base_path}")
    for file_path in base_path.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in image_exts:
            image_files.append(file_path)
    
    print(f"[INFO] 이미지 파일: {len(image_files)}개")
    if dry_run:
        print("[INFO] DRY RUN 모드: 파일을 실제로 삭제하지 않습니다.")
    
    # 통계
    stats = {
        'kept': 0,
        'deleted': 0,
        'error': 0
    }
    
    # 병렬 처리
    if image_files:
        print(f"\n[INFO] 이미지 확인 중 (병렬 워커: {max_workers})...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(check_and_remove_image, f, target_size, dry_run): f
                for f in image_files
            }
            
            with tqdm(total=len(image_files), desc="이미지 확인", unit="img") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    status = result[0]
                    
                    if status == 'kept':
                        stats['kept'] += 1
                    elif status == 'deleted':
                        stats['deleted'] += 1
                    elif status == 'error':
                        stats['error'] += 1
                        print(f"\n[ERROR] {result[1]}: {result[2]}")
                    
                    pbar.update(1)
    
    # 결과 출력
    print("\n" + "=" * 60)
    print("처리 완료")
    print("=" * 60)
    print(f"✅ 유지 (224x224): {stats['kept']:,}개")
    print(f"❌ 삭제 (크기 불일치): {stats['deleted']:,}개")
    print(f"⚠️  에러: {stats['error']:,}개")
    if stats['kept'] + stats['deleted'] > 0:
        print(f"📊 삭제율: {stats['deleted'] / (stats['kept'] + stats['deleted']) * 100:.2f}%")
    print("=" * 60)
    
    if dry_run:
        print("\n[INFO] DRY RUN 모드였습니다. 실제 파일은 삭제되지 않았습니다.")
        print("[INFO] 실제로 실행하려면 --dry-run 옵션을 제거하세요.")


def main():
    parser = argparse.ArgumentParser(
        description='224x224가 아닌 이미지 파일 삭제'
    )
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='처리할 데이터 디렉토리 경로'
    )
    parser.add_argument(
        '--target_size',
        type=int,
        default=224,
        help='목표 이미지 크기 (기본값: 224)'
    )
    parser.add_argument(
        '--max_workers',
        type=int,
        default=4,
        help='병렬 처리 워커 수 (기본값: 4)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='실제로 파일을 삭제하지 않고 시뮬레이션만 실행'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("이미지 크기 확인 및 정리 스크립트")
    print("=" * 60)
    print(f"데이터 경로: {args.data_path}")
    print(f"목표 크기: {args.target_size}x{args.target_size}")
    print(f"병렬 워커: {args.max_workers}")
    print(f"DRY RUN: {'예 (시뮬레이션만)' if args.dry_run else '아니오 (실제 실행)'}")
    print("=" * 60)
    
    if not args.dry_run:
        confirm = input("\n⚠️  크기가 맞지 않는 이미지 파일이 삭제됩니다. 계속하시겠습니까? (yes/no): ")
        if confirm.lower() != 'yes':
            print("취소되었습니다.")
            return
    
    cleanup_images(
        base_path=args.data_path,
        target_size=(args.target_size, args.target_size),
        max_workers=args.max_workers,
        dry_run=args.dry_run
    )


if __name__ == '__main__':
    main()

