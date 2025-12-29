# -*- coding: utf-8 -*-
"""
얼굴 크롭 전처리 스크립트
- RetinaFace로 얼굴 검출 후 224x224로 크롭
- 얼굴이 검출되면 원본 파일을 크롭 이미지로 덮어쓰기
- 얼굴이 검출 안 되면 파일 삭제
"""
import os
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2

# RetinaFace import
try:
    from retinaface import RetinaFace
    RETINAFACE_AVAILABLE = True
    print("[INFO] RetinaFace 사용 가능 - 얼굴 크롭 시작")
except ImportError:
    RETINAFACE_AVAILABLE = False
    print("[ERROR] RetinaFace가 설치되지 않았습니다.")
    print("[INFO] 설치 방법: pip install retina-face")
    exit(1)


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

        if not faces or isinstance(faces, tuple):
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

    except Exception as e:
        return None


def process_single_file(file_path, target_size=(224, 224), dry_run=False):
    """
    단일 파일 처리: 얼굴 검출 후 덮어쓰기 또는 삭제

    Args:
        file_path: 파일 경로
        target_size: 크롭 이미지 크기
        dry_run: True면 실제로 파일을 수정하지 않고 시뮬레이션만

    Returns:
        ('success', file_path) - 얼굴 검출 성공
        ('deleted', file_path) - 얼굴 검출 실패로 삭제
        ('error', file_path) - 처리 중 에러
    """
    try:
        # 이미지 로드
        img = Image.open(file_path).convert('RGB')

        # 얼굴 검출
        face_img = detect_and_crop_face_retinaface(img, target_size=target_size)

        if face_img is not None:
            # 얼굴 검출 성공: 원본 파일에 덮어쓰기
            if not dry_run:
                face_img.save(file_path, quality=95)
            return ('success', file_path)
        else:
            # 얼굴 검출 실패: 파일 삭제
            if not dry_run:
                os.remove(file_path)
            return ('deleted', file_path)

    except Exception as e:
        return ('error', file_path, str(e))


def process_video_face_crop(video_path, target_size=(224, 224), dry_run=False):
    """
    비디오의 모든 프레임을 얼굴 크롭한 후 다시 비디오로 저장 (원본 덮어쓰기)

    Args:
        video_path: 비디오 파일 경로
        target_size: 크롭 이미지 크기
        dry_run: True면 실제로 파일을 수정하지 않고 시뮬레이션만

    Returns:
        ('success', video_path) - 처리 성공
        ('deleted', video_path) - 얼굴이 하나도 검출 안 됨
        ('error', video_path, error_msg) - 처리 중 에러
    """
    video_path_obj = Path(video_path)
    temp_video_path = video_path_obj.parent / f"{video_path_obj.stem}_temp{video_path_obj.suffix}"

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return ('error', video_path, "Cannot open video")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if video_fps == 0 or total_frames == 0:
            cap.release()
            if not dry_run:
                try:
                    os.remove(video_path)
                except:
                    pass
            return ('deleted', video_path)

        # VideoWriter는 첫 얼굴 검출 시점에 생성 (지연 초기화)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_width, out_height = target_size[0], target_size[1]
        out = None

        face_detected_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)

            # 얼굴 검출 및 크롭
            face_img = detect_and_crop_face_retinaface(frame_pil, target_size=target_size)

            if face_img is not None:
                # 첫 얼굴 검출 시점에 VideoWriter 생성
                if out is None and not dry_run:
                    out = cv2.VideoWriter(str(temp_video_path), fourcc, video_fps, (out_width, out_height))
                    if not out.isOpened():
                        cap.release()
                        return ('error', video_path, "Cannot create VideoWriter")

                # 얼굴 검출 성공: 즉시 비디오에 쓰기 (메모리 절약)
                face_np = np.array(face_img)
                face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)

                if out is not None:
                    out.write(face_bgr)

                face_detected_count += 1
            # 얼굴이 검출되지 않으면 해당 프레임은 스킵

        cap.release()

        # VideoWriter 해제
        if out is not None:
            out.release()

        # 얼굴이 하나도 검출되지 않은 경우
        if face_detected_count == 0:
            # 임시 파일이 생성되었다면 삭제
            if temp_video_path.exists():
                try:
                    temp_video_path.unlink()
                except:
                    pass

            # 원본 비디오 삭제
            if not dry_run:
                try:
                    os.remove(video_path)
                except:
                    pass
            return ('deleted', video_path)

        # 임시 파일을 원본 파일로 교체 (안전하게)
        if not dry_run:
            try:
                # replace()는 원자적 연산 (Windows에서도 안전)
                temp_video_path.replace(video_path_obj)
            except Exception as e:
                # 실패 시 수동으로 시도
                try:
                    if video_path_obj.exists():
                        video_path_obj.unlink()
                    temp_video_path.rename(video_path_obj)
                except:
                    return ('error', video_path, f"Cannot replace video: {e}")

            return ('success', video_path)
        else:
            # Dry run: 임시 파일 삭제
            if temp_video_path.exists():
                try:
                    temp_video_path.unlink()
                except:
                    pass
            return ('success', video_path)

    except Exception as e:
        # 에러 발생 시 임시 파일 정리
        if out is not None:
            try:
                out.release()
            except:
                pass

        if temp_video_path.exists():
            try:
                temp_video_path.unlink()
            except:
                pass

        return ('error', video_path, str(e))


def process_video_frames(video_path, target_size=(224, 224), num_frames=8, dry_run=False):
    """
    비디오에서 프레임 추출 후 얼굴 크롭하여 이미지로 저장

    Args:
        video_path: 비디오 파일 경로
        target_size: 크롭 이미지 크기
        num_frames: 추출할 프레임 수
        dry_run: True면 실제로 파일을 수정하지 않고 시뮬레이션만

    Returns:
        ('success', saved_count) - 저장된 프레임 수
        ('deleted', video_path) - 얼굴이 하나도 검출 안 됨
        ('error', video_path) - 처리 중 에러
    """
    try:
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            if not dry_run:
                os.remove(video_path)
            return ('deleted', video_path)

        # 균등하게 프레임 샘플링
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        # 프레임 추출 및 얼굴 검출
        saved_count = 0
        video_name = video_path.stem
        video_dir = video_path.parent

        for idx, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if not ret:
                continue

            # BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)

            # 얼굴 검출
            face_img = detect_and_crop_face_retinaface(frame_pil, target_size=target_size)

            if face_img is not None:
                # 얼굴 검출 성공: 이미지로 저장
                if not dry_run:
                    output_path = video_dir / f"{video_name}_frame{idx:03d}.jpg"
                    face_img.save(output_path, quality=95)
                saved_count += 1

        cap.release()

        # 원본 비디오 삭제
        if not dry_run:
            os.remove(video_path)

        if saved_count > 0:
            return ('success', saved_count)
        else:
            return ('deleted', video_path)

    except Exception as e:
        return ('error', video_path, str(e))


def process_directory(
    base_path,
    target_size=(224, 224),
    max_workers=4,
    dry_run=False,
    process_videos=False,
    num_frames=8,
    crop_video_frames=False
):
    """
    디렉토리 내의 모든 이미지/비디오 파일 처리

    Args:
        base_path: 처리할 디렉토리 경로
        target_size: 크롭 이미지 크기
        max_workers: 병렬 처리 워커 수
        dry_run: True면 실제로 파일을 수정하지 않고 시뮬레이션만
        process_videos: 비디오도 처리할지 여부
        num_frames: 비디오에서 추출할 프레임 수 (crop_video_frames=False일 때만 사용)
        crop_video_frames: True면 비디오의 모든 프레임을 얼굴 크롭한 후 비디오로 저장
    """
    base_path = Path(base_path)

    # 파일 수집
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

    image_files = []
    video_files = []

    print(f"\n[INFO] 파일 수집 중: {base_path}")
    for file_path in base_path.rglob('*'):
        if file_path.is_file():
            ext = file_path.suffix.lower()
            if ext in image_exts:
                image_files.append(file_path)
            elif process_videos and ext in video_exts:
                video_files.append(file_path)

    print(f"[INFO] 이미지 파일: {len(image_files)}개")
    if process_videos:
        print(f"[INFO] 비디오 파일: {len(video_files)}개")

    if dry_run:
        print("[INFO] DRY RUN 모드: 파일을 실제로 수정하지 않습니다.")

    # 통계
    stats = {
        'success': 0,
        'deleted': 0,
        'error': 0
    }

    # 이미지 처리
    if image_files:
        print(f"\n[INFO] 이미지 처리 중 (병렬 워커: {max_workers})...")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_single_file, f, target_size, dry_run): f
                for f in image_files
            }

            with tqdm(total=len(image_files), desc="이미지 처리", unit="img") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    status = result[0]

                    if status == 'success':
                        stats['success'] += 1
                    elif status == 'deleted':
                        stats['deleted'] += 1
                    elif status == 'error':
                        stats['error'] += 1
                        print(f"\n[ERROR] {result[1]}: {result[2]}")

                    pbar.update(1)

    # 비디오 처리 (순차 처리 - 병렬 처리는 복잡도 증가)
    if process_videos and video_files:
        if crop_video_frames:
            print(f"\n[INFO] 비디오 얼굴 크롭 처리 중 (모든 프레임 크롭 후 비디오로 저장)...")
            for video_path in tqdm(video_files, desc="비디오 얼굴 크롭", unit="video"):
                result = process_video_face_crop(video_path, target_size, dry_run)
                status = result[0]

                if status == 'success':
                    stats['success'] += 1
                elif status == 'deleted':
                    stats['deleted'] += 1
                elif status == 'error':
                    stats['error'] += 1
                    print(f"\n[ERROR] {result[1]}: {result[2]}")
        else:
            print(f"\n[INFO] 비디오 프레임 추출 처리 중...")
            for video_path in tqdm(video_files, desc="비디오 처리", unit="video"):
                result = process_video_frames(video_path, target_size, num_frames, dry_run)
                status = result[0]

                if status == 'success':
                    stats['success'] += result[1]  # 저장된 프레임 수
                elif status == 'deleted':
                    stats['deleted'] += 1
                elif status == 'error':
                    stats['error'] += 1
                    print(f"\n[ERROR] {result[1]}: {result[2]}")

    # 결과 출력
    print("\n" + "=" * 60)
    print("처리 완료")
    print("=" * 60)
    print(f"✅ 얼굴 검출 성공: {stats['success']:,}개")
    print(f"❌ 얼굴 검출 실패 (삭제): {stats['deleted']:,}개")
    print(f"⚠️  에러: {stats['error']:,}개")
    print(f"📊 성공률: {stats['success'] / (stats['success'] + stats['deleted']) * 100:.2f}%")
    print("=" * 60)

    if dry_run:
        print("\n[INFO] DRY RUN 모드였습니다. 실제 파일은 수정되지 않았습니다.")
        print("[INFO] 실제로 실행하려면 --dry-run 옵션을 제거하세요.")


def main():
    parser = argparse.ArgumentParser(
        description='RetinaFace로 얼굴 크롭 후 원본 파일 덮어쓰기/삭제'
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
        help='크롭 이미지 크기 (기본값: 224)'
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
        help='실제로 파일을 수정하지 않고 시뮬레이션만 실행'
    )
    parser.add_argument(
        '--process-videos',
        action='store_true',
        help='비디오 파일도 처리'
    )
    parser.add_argument(
        '--crop-video-frames',
        action='store_true',
        help='비디오의 모든 프레임을 얼굴 크롭한 후 비디오로 저장 (원본 덮어쓰기)'
    )
    parser.add_argument(
        '--num_frames',
        type=int,
        default=8,
        help='비디오에서 추출할 프레임 수 (기본값: 8, crop-video-frames=False일 때만 사용)'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("RetinaFace 얼굴 크롭 전처리 스크립트")
    print("=" * 60)
    print(f"데이터 경로: {args.data_path}")
    print(f"크롭 크기: {args.target_size}x{args.target_size}")
    print(f"병렬 워커: {args.max_workers}")
    print(f"비디오 처리: {'예' if args.process_videos else '아니오'}")
    if args.process_videos:
        if args.crop_video_frames:
            print(f"비디오 처리 모드: 모든 프레임 얼굴 크롭 후 비디오로 저장 (원본 덮어쓰기)")
        else:
            print(f"비디오 처리 모드: 프레임 추출 후 이미지로 저장")
            print(f"비디오 프레임 수: {args.num_frames}")
    print(f"DRY RUN: {'예 (시뮬레이션만)' if args.dry_run else '아니오 (실제 실행)'}")
    print("=" * 60)

    if not args.dry_run:
        confirm = input("\n⚠️  원본 파일이 수정/삭제됩니다. 계속하시겠습니까? (yes/no): ")
        if confirm.lower() != 'yes':
            print("취소되었습니다.")
            return

    process_directory(
        base_path=args.data_path,
        target_size=(args.target_size, args.target_size),
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        process_videos=args.process_videos,
        num_frames=args.num_frames,
        crop_video_frames=args.crop_video_frames
    )


if __name__ == '__main__':
    main()
