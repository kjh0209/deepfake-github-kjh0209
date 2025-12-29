# -*- coding: utf-8 -*-
"""
비디오 전처리 스크립트: 5초가 넘는 비디오를 5초 단위로 분할 (병렬 처리)
"""
import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count


def get_video_duration(video_path):
    """비디오 길이(초) 반환"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    if fps == 0:
        return None
    
    duration = frame_count / fps
    return duration


def split_video(video_path, output_dir, segment_duration=5.0):
    """
    비디오를 segment_duration 초 단위로 분할하여 저장
    
    Args:
        video_path: 원본 비디오 경로
        output_dir: 분할된 비디오를 저장할 디렉토리
        segment_duration: 분할 길이 (초)
    
    Returns:
        생성된 비디오 파일 경로 리스트
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Warning: Cannot open video: {video_path}")
        return []
    
    # 비디오 정보
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps == 0:
        cap.release()
        print(f"Warning: Invalid FPS for video: {video_path}")
        return []
    
    # 코덱 설정
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    segment_frames = int(fps * segment_duration)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_stem = Path(video_path).stem
    video_ext = Path(video_path).suffix
    
    created_files = []
    segment_idx = 0
    frame_idx = 0
    
    # 첫 번째 세그먼트 작성자 초기화
    output_path = output_dir / f"{video_stem}_part{segment_idx:03d}{video_ext}"
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        out.write(frame)
        frame_idx += 1
        
        # 세그먼트 완료
        if frame_idx >= segment_frames:
            out.release()
            created_files.append(str(output_path))
            
            # 다음 세그먼트 시작
            segment_idx += 1
            output_path = output_dir / f"{video_stem}_part{segment_idx:03d}{video_ext}"
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            frame_idx = 0
    
    # 마지막 세그먼트 닫기
    if frame_idx > 0:
        out.release()
        created_files.append(str(output_path))
    else:
        # 마지막 세그먼트가 비어있으면 파일 삭제
        if output_path.exists():
            output_path.unlink()
    
    cap.release()
    return created_files


def process_single_video(video_path, segment_duration=5.0, dry_run=False):
    """
    단일 비디오 처리 (병렬 처리용)

    Args:
        video_path: 비디오 파일 경로
        segment_duration: 분할 길이 (초)
        dry_run: True면 실제로 파일을 수정하지 않고 정보만 출력

    Returns:
        (status, info) 튜플
        status: 'processed', 'skipped', 'split', 'error'
        info: 처리 정보 딕셔너리
    """
    video_path = Path(video_path)
    if not video_path.exists():
        return ('error', {'path': str(video_path), 'reason': 'file not found'})

    # 비디오 길이 확인
    duration = get_video_duration(video_path)
    if duration is None:
        return ('error', {'path': str(video_path), 'reason': 'cannot read video'})

    # 5초 이하면 스킵
    if duration <= segment_duration:
        return ('skipped', {'path': str(video_path), 'duration': duration})

    # 출력 디렉토리 (원본과 같은 디렉토리)
    output_dir = video_path.parent

    if not dry_run:
        # 비디오 분할
        created_files = split_video(video_path, output_dir, segment_duration)

        if created_files:
            # 원본 파일 삭제
            try:
                video_path.unlink()
                return ('split', {
                    'path': str(video_path),
                    'duration': duration,
                    'segments': len(created_files),
                    'deleted': True
                })
            except Exception as e:
                return ('split', {
                    'path': str(video_path),
                    'duration': duration,
                    'segments': len(created_files),
                    'deleted': False,
                    'error': str(e)
                })
        else:
            return ('error', {'path': str(video_path), 'reason': 'segment creation failed'})
    else:
        # Dry run: 계산만 수행
        num_segments = int(np.ceil(duration / segment_duration))
        return ('split', {
            'path': str(video_path),
            'duration': duration,
            'segments': num_segments,
            'dry_run': True
        })


def process_video_dataset(base_path, segment_duration=5.0, dry_run=False, max_workers=None):
    """
    비디오 데이터셋을 병렬 처리하여 5초가 넘는 비디오를 분할

    Args:
        base_path: 데이터 루트 경로
        segment_duration: 분할 길이 (초)
        dry_run: True면 실제로 파일을 수정하지 않고 정보만 출력
        max_workers: 병렬 처리 워커 수 (None이면 자동 설정)
    """
    from data_loader import load_video_paths_and_labels

    # 워커 수 자동 설정
    if max_workers is None:
        max_workers = min(cpu_count(), 8)  # 최대 8개

    # 비디오 경로 로드
    video_paths, video_labels = load_video_paths_and_labels(base_path)

    print(f"총 {len(video_paths)}개의 비디오 파일 발견")
    print(f"분할 길이: {segment_duration}초")
    print(f"병렬 워커 수: {max_workers}")
    print(f"Dry run: {dry_run}")
    print("-" * 60)

    total_processed = 0
    total_split = 0
    total_deleted = 0
    total_created = 0
    total_skipped = 0
    total_errors = 0

    # 병렬 처리
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 모든 비디오 제출
        futures = {
            executor.submit(process_single_video, video_path, segment_duration, dry_run): video_path
            for video_path in video_paths
        }

        # 진행 상황 표시
        with tqdm(total=len(video_paths), desc="비디오 처리", unit="video") as pbar:
            for future in as_completed(futures):
                try:
                    status, info = future.result()
                    total_processed += 1

                    if status == 'split':
                        total_split += 1
                        total_created += info['segments']
                        if not dry_run and info.get('deleted', False):
                            total_deleted += 1
                    elif status == 'skipped':
                        total_skipped += 1
                    elif status == 'error':
                        total_errors += 1

                    pbar.update(1)

                except Exception as e:
                    total_errors += 1
                    pbar.update(1)

    print("\n" + "=" * 60)
    print("처리 완료!")
    print(f"총 처리된 비디오: {total_processed}")
    print(f"분할된 비디오: {total_split}")
    print(f"생성된 세그먼트: {total_created}")
    print(f"스킵된 비디오 (5초 이하): {total_skipped}")
    print(f"에러: {total_errors}")
    if not dry_run:
        print(f"삭제된 원본 파일: {total_deleted}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="비디오 데이터셋 전처리: 5초 단위로 분할 (병렬 처리)")
    parser.add_argument("--data_path", type=str, default="./data_i",
                        help="데이터 루트 경로")
    parser.add_argument("--segment_duration", type=float, default=5.0,
                        help="분할 길이 (초)")
    parser.add_argument("--max_workers", type=int, default=None,
                        help="병렬 처리 워커 수 (기본값: CPU 코어 수, 최대 8)")
    parser.add_argument("--dry_run", action="store_true",
                        help="실제로 파일을 수정하지 않고 정보만 출력")

    args = parser.parse_args()

    # 확인
    if not args.dry_run:
        response = input(f"\n경고: {args.data_path}의 비디오 파일들이 수정/삭제됩니다.\n"
                        f"계속하시겠습니까? (yes/no): ")
        if response.lower() != 'yes':
            print("취소되었습니다.")
            exit(0)

    process_video_dataset(
        base_path=args.data_path,
        segment_duration=args.segment_duration,
        dry_run=args.dry_run,
        max_workers=args.max_workers
    )

