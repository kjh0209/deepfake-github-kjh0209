# -*- coding: utf-8 -*-
"""
비디오 전처리 스크립트: 프레임 샘플링 + 얼굴 크롭 (고속 병렬 처리)
- 5초 비디오에서 8-16개 프레임만 샘플링
- 각 프레임 얼굴 검출 후 224x224로 크롭
- 크롭된 프레임으로 비디오 재생성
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


def detect_and_crop_face_retinaface(image, target_size=(224, 224), factor=1.3, confidence_threshold=0.9):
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


def process_single_video_sampled(video_path, num_frames=8, target_size=(224, 224), dry_run=False):
    """
    단일 비디오 처리: 프레임 샘플링 + 얼굴 크롭 (병렬 처리용)

    Args:
        video_path: 비디오 파일 경로
        num_frames: 샘플링할 프레임 수 (기본 8)
        target_size: 크롭 이미지 크기
        dry_run: True면 실제로 파일을 수정하지 않음

    Returns:
        (status, info) 튜플
        status: 'success', 'deleted', 'error'
        info: 처리 정보 딕셔너리
    """
    video_path = Path(video_path)

    if not video_path.exists():
        return ('error', {'path': str(video_path), 'reason': 'file not found'})

    temp_video_path = video_path.parent / f"{video_path.stem}_temp{video_path.suffix}"

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return ('error', {'path': str(video_path), 'reason': 'cannot open video'})

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if video_fps == 0 or total_frames == 0:
            cap.release()
            if not dry_run:
                try:
                    video_path.unlink()
                except:
                    pass
            return ('deleted', {'path': str(video_path), 'reason': 'invalid video'})

        # 프레임 샘플링 인덱스 계산
        if total_frames <= num_frames:
            # 프레임이 적으면 모두 사용
            frame_indices = list(range(total_frames))
        else:
            # 균등하게 샘플링
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        # 샘플링된 프레임 처리
        cropped_frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            # BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)

            # 얼굴 검출 및 크롭
            face_img = detect_and_crop_face_retinaface(frame_pil, target_size=target_size)

            if face_img is not None:
                # PIL to numpy (BGR for OpenCV)
                face_np = np.array(face_img)
                face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
                cropped_frames.append(face_bgr)

        cap.release()

        # 얼굴이 하나도 검출 안 되면 삭제
        if len(cropped_frames) == 0:
            if not dry_run:
                try:
                    video_path.unlink()
                except:
                    pass
            return ('deleted', {'path': str(video_path), 'reason': 'no face detected'})

        # 크롭된 프레임으로 비디오 재생성
        if not dry_run:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(temp_video_path),
                fourcc,
                video_fps,
                (target_size[0], target_size[1])
            )

            if not out.isOpened():
                return ('error', {'path': str(video_path), 'reason': 'cannot create output video'})

            for frame in cropped_frames:
                out.write(frame)

            out.release()

            # 원본 파일을 임시 파일로 교체
            try:
                temp_video_path.replace(video_path)
            except Exception:
                # Fallback
                if video_path.exists():
                    video_path.unlink()
                temp_video_path.rename(video_path)

        return ('success', {
            'path': str(video_path),
            'sampled_frames': len(frame_indices),
            'face_frames': len(cropped_frames)
        })

    except Exception as e:
        return ('error', {'path': str(video_path), 'reason': str(e)})


def process_video_dataset_sampled(base_path, num_frames=8, target_size=(224, 224),
                                  dry_run=False, max_workers=None):
    """
    비디오 데이터셋 병렬 처리: 프레임 샘플링 + 얼굴 크롭

    Args:
        base_path: 데이터 루트 경로
        num_frames: 비디오당 샘플링할 프레임 수
        target_size: 크롭 이미지 크기
        dry_run: True면 시뮬레이션만
        max_workers: 병렬 처리 워커 수 (None이면 자동)
    """
    from data_loader import load_video_paths_and_labels

    # 워커 수 자동 설정
    if max_workers is None:
        max_workers = min(cpu_count(), 8)

    # 비디오 경로 로드
    video_paths, video_labels = load_video_paths_and_labels(base_path)

    print(f"[INFO] 총 {len(video_paths)}개의 비디오 파일 발견")
    print(f"[INFO] 샘플링 프레임 수: {num_frames}개/비디오")
    print(f"[INFO] 크롭 크기: {target_size}")
    print(f"[INFO] 병렬 워커 수: {max_workers}")
    print(f"[INFO] Dry run: {dry_run}")
    print(f"[INFO] 예상 처리 프레임 수: {len(video_paths) * num_frames:,}개")
    print("-" * 60)

    total_processed = 0
    total_success = 0
    total_deleted = 0
    total_errors = 0
    total_sampled_frames = 0
    total_face_frames = 0

    # 병렬 처리
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 모든 비디오 제출
        futures = {
            executor.submit(
                process_single_video_sampled,
                video_path,
                num_frames,
                target_size,
                dry_run
            ): video_path
            for video_path in video_paths
        }

        # 진행 상황 표시
        with tqdm(total=len(video_paths), desc="비디오 처리", unit="video") as pbar:
            for future in as_completed(futures):
                try:
                    status, info = future.result()
                    total_processed += 1

                    if status == 'success':
                        total_success += 1
                        total_sampled_frames += info.get('sampled_frames', 0)
                        total_face_frames += info.get('face_frames', 0)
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
    print(f"총 처리된 비디오: {total_processed}")
    print(f"성공: {total_success}")
    print(f"삭제 (얼굴 없음): {total_deleted}")
    print(f"에러: {total_errors}")
    print(f"총 샘플링된 프레임: {total_sampled_frames:,}개")
    print(f"얼굴 검출된 프레임: {total_face_frames:,}개")
    if total_sampled_frames > 0:
        print(f"얼굴 검출률: {total_face_frames / total_sampled_frames * 100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="비디오 데이터셋 전처리: 프레임 샘플링 + 얼굴 크롭 (고속)"
    )
    parser.add_argument("--data_path", type=str, default="./data_i",
                        help="데이터 루트 경로")
    parser.add_argument("--num_frames", type=int, default=8,
                        help="비디오당 샘플링할 프레임 수 (기본 8)")
    parser.add_argument("--target_size", type=int, nargs=2, default=[224, 224],
                        help="크롭 이미지 크기 (기본 224 224)")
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

    process_video_dataset_sampled(
        base_path=args.data_path,
        num_frames=args.num_frames,
        target_size=tuple(args.target_size),
        dry_run=args.dry_run,
        max_workers=args.max_workers
    )
