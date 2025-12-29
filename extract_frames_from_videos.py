# -*- coding: utf-8 -*-
"""
비디오에서 1초에 한 개의 프레임씩 추출하여 이미지 데이터셋 생성
또는 비디오의 모든 프레임을 얼굴 크롭한 후 비디오로 다시 저장
"""
import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
from PIL import Image


def extract_frames_from_video(video_path, output_dir, fps_interval=1.0, crop_face=False, save_as_video=False):
    """
    비디오에서 1초에 한 개의 프레임씩 추출 (또는 모든 프레임을 얼굴 크롭 후 비디오로 저장)
    
    Args:
        video_path: 비디오 파일 경로
        output_dir: 프레임을 저장할 디렉토리 (또는 비디오 저장 경로)
        fps_interval: 프레임 추출 간격 (초 단위, 기본값: 1.0초)
        crop_face: True면 얼굴 크롭 수행
        save_as_video: True면 크롭된 프레임들을 비디오로 저장 (원본 덮어쓰기)
    
    Returns:
        추출된 프레임 파일 경로 리스트 (또는 저장된 비디오 경로)
    """
    from data_loader import detect_and_crop_face_retinaface, RETINAFACE_AVAILABLE
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Warning: Cannot open video: {video_path}")
        return []
    
    # 비디오 정보
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if video_fps == 0:
        cap.release()
        print(f"Warning: Invalid FPS for video: {video_path}")
        return []
    
    # 비디오로 저장하는 경우
    if save_as_video and crop_face:
        # 모든 프레임을 읽어서 얼굴 크롭 후 비디오로 저장
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_video_path = Path(video_path)  # 원본 비디오 경로 (덮어쓰기)
        temp_video_path = output_video_path.parent / f"{output_video_path.stem}_temp{output_video_path.suffix}"
        
        # 크롭된 프레임 크기 (224x224)
        out_width, out_height = 224, 224
        out = cv2.VideoWriter(str(temp_video_path), fourcc, video_fps, (out_width, out_height))
        
        cropped_frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            
            # 얼굴 크롭
            if RETINAFACE_AVAILABLE:
                face_img = detect_and_crop_face_retinaface(frame_pil, target_size=(224, 224))
                if face_img is not None:
                    # PIL to numpy (RGB)
                    face_np = np.array(face_img)
                    # RGB to BGR for OpenCV
                    face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
                    out.write(face_bgr)
                    cropped_frames.append(face_bgr)
                else:
                    # 얼굴이 검출되지 않으면 원본 프레임을 224x224로 리사이즈
                    resized = cv2.resize(frame, (out_width, out_height))
                    out.write(resized)
                    cropped_frames.append(resized)
            else:
                # RetinaFace가 없으면 원본 프레임을 224x224로 리사이즈
                resized = cv2.resize(frame, (out_width, out_height))
                out.write(resized)
                cropped_frames.append(resized)
            
            frame_count += 1
        
        cap.release()
        out.release()
        
        # 임시 파일을 원본 파일로 교체
        if temp_video_path.exists():
            if output_video_path.exists():
                output_video_path.unlink()
            temp_video_path.rename(output_video_path)
            print(f"  -> 비디오 저장 완료: {output_video_path.name} ({len(cropped_frames)} 프레임)")
            return [str(output_video_path)]
        else:
            return []
    
    # 이미지로 저장하는 경우 (기존 로직)
    # 프레임 간격 계산 (1초에 한 개)
    frame_interval = int(video_fps * fps_interval)
    
    # 출력 디렉토리 생성
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_stem = Path(video_path).stem
    extracted_frames = []
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 1초마다 프레임 저장
        if frame_count % frame_interval == 0:
            # 파일명: {비디오명}_frame{인덱스:06d}.jpg
            frame_filename = f"{video_stem}_frame{saved_count:06d}.jpg"
            frame_path = output_dir / frame_filename
            
            # 얼굴 크롭이 활성화된 경우
            if crop_face:
                from data_loader import detect_and_crop_face_retinaface, RETINAFACE_AVAILABLE
                # BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                if RETINAFACE_AVAILABLE:
                    face_img = detect_and_crop_face_retinaface(frame_pil, target_size=(224, 224))
                    if face_img is not None:
                        # 크롭된 얼굴 이미지 저장
                        face_img.save(str(frame_path), 'JPEG', quality=95)
                        extracted_frames.append(str(frame_path))
                        saved_count += 1
                    # 얼굴이 검출되지 않으면 스킵
                else:
                    # RetinaFace가 없으면 원본 프레임 저장
                    cv2.imwrite(str(frame_path), frame)
                    extracted_frames.append(str(frame_path))
                    saved_count += 1
            else:
                # 얼굴 크롭 없이 원본 프레임 저장
                cv2.imwrite(str(frame_path), frame)
                extracted_frames.append(str(frame_path))
                saved_count += 1
        
        frame_count += 1
    
    cap.release()
    return extracted_frames


def extract_frames_from_dataset(base_path, output_base_path='./data_i/images', fps_interval=1.0, 
                                 dry_run=False, crop_face=False, save_as_video=False, video_step=1):
    """
    비디오 데이터셋에서 프레임을 추출하여 이미지 데이터셋 생성
    또는 비디오의 모든 프레임을 얼굴 크롭한 후 비디오로 다시 저장
    
    Args:
        base_path: 비디오 데이터셋 루트 경로
        output_base_path: 추출된 프레임을 저장할 루트 경로 (save_as_video=True면 무시)
        fps_interval: 프레임 추출 간격 (초 단위, save_as_video=True면 무시)
        dry_run: True면 실제로 파일을 생성하지 않고 정보만 출력
        crop_face: True면 얼굴 크롭 수행
        save_as_video: True면 크롭된 프레임들을 비디오로 저장 (원본 덮어쓰기)
        video_step: k step마다 하나씩 비디오 선택 (예: k=2 -> 1,3,5번째 비디오만 처리)
    """
    from data_loader import load_video_paths_and_labels
    
    # 비디오 경로 로드
    video_paths, video_labels = load_video_paths_and_labels(base_path)
    
    print(f"총 {len(video_paths)}개의 비디오 파일 발견")
    if save_as_video:
        print(f"모드: 비디오 얼굴 크롭 후 원본 덮어쓰기")
        print(f"얼굴 크롭: {crop_face}")
    else:
        print(f"모드: 프레임 추출 (이미지 저장)")
        print(f"프레임 추출 간격: {fps_interval}초")
        print(f"얼굴 크롭: {crop_face}")
    print(f"비디오 선택 step: {video_step} (k={video_step} -> {video_step}개마다 1개씩 선택)")
    print(f"Dry run: {dry_run}")
    print("-" * 60)
    
    # 라벨별로 디렉토리 구조 유지
    # 비디오 경로에서 라벨 정보를 추출하여 동일한 구조로 이미지 저장
    total_extracted = 0
    total_videos = 0
    
    # 비디오 경로를 라벨별로 그룹화
    label_groups = {}
    for video_path, label in zip(video_paths, video_labels):
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append((video_path, label))
    
    for label, video_list in label_groups.items():
        label_name = "fake" if label == 1 else "real"
        
        # k step마다 비디오 선택 (예: k=2 -> 인덱스 0, 2, 4, ...)
        selected_videos = video_list[::video_step]
        
        print(f"\n처리 중: {label_name} (label={label}), 전체 {len(video_list)}개 중 {len(selected_videos)}개 비디오 선택")
        
        for video_path, video_label in tqdm(selected_videos, desc=f"Extracting {label_name}"):
            video_path = Path(video_path)
            if not video_path.exists():
                continue
            
            # 출력 경로 결정: 비디오의 상대 경로 구조를 유지
            # 예: ./data_i/videos/DFD/.../video.mp4 
            # -> ./data_i/images/DFD/.../video_stem/
            video_path_str = str(video_path)
            base_path_str = str(Path(base_path).resolve())
            
            # 비디오 경로에서 'videos'를 'images'로 바꾸고, 파일명을 디렉토리로 변환
            if 'videos' in video_path_str:
                # 'videos'를 'images'로 치환
                image_path_str = video_path_str.replace('videos', 'images')
                # 파일 경로를 디렉토리 경로로 변환 (확장자 제거 후 디렉토리로)
                image_dir_path = Path(image_path_str).parent / video_path.stem
                output_dir = image_dir_path
            else:
                # 'videos'가 없는 경우 (base_path가 이미 videos를 포함하지 않는 경우)
                # base_path 기준으로 상대 경로 계산
                try:
                    relative_path = video_path.relative_to(Path(base_path))
                    output_dir = Path(output_base_path) / relative_path.parent / video_path.stem
                except ValueError:
                    # 상대 경로 계산 실패 시, 파일명만 사용
                    output_dir = Path(output_base_path) / video_path.stem
            
            if not dry_run:
                if save_as_video:
                    # 비디오로 저장 (원본 덮어쓰기)
                    extracted = extract_frames_from_video(
                        video_path,
                        output_dir=None,  # 비디오 저장 시 무시
                        fps_interval=fps_interval,
                        crop_face=crop_face,
                        save_as_video=True
                    )
                    total_extracted += len(extracted)
                else:
                    # 프레임 추출 (이미지 저장)
                    extracted = extract_frames_from_video(
                        video_path, 
                        output_dir, 
                        fps_interval=fps_interval,
                        crop_face=crop_face,
                        save_as_video=False
                    )
                    total_extracted += len(extracted)
            else:
                # Dry run: 비디오 길이 추정
                cap = cv2.VideoCapture(str(video_path))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    duration = frame_count / fps if fps > 0 else 0
                    estimated_frames = int(duration / fps_interval) if duration > 0 else 0
                    total_extracted += estimated_frames
                    cap.release()
            
            total_videos += 1
    
    print("\n" + "=" * 60)
    print("프레임 추출 완료!")
    print(f"처리된 비디오: {total_videos}")
    print(f"추출된 프레임: {total_extracted}")
    if not dry_run:
        print(f"이미지 저장 경로: {output_base_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="비디오에서 프레임 추출: 1초에 한 개씩 또는 얼굴 크롭 후 비디오로 저장")
    parser.add_argument("--data_path", type=str, default="./data_i",
                        help="비디오 데이터셋 루트 경로")
    parser.add_argument("--output_path", type=str, default="./data_i/images",
                        help="추출된 프레임을 저장할 루트 경로 (save_as_video=True면 무시)")
    parser.add_argument("--fps_interval", type=float, default=1.0,
                        help="프레임 추출 간격 (초 단위, 기본값: 1.0, save_as_video=True면 무시)")
    parser.add_argument("--crop_face", action="store_true",
                        help="얼굴 크롭 수행 (RetinaFace 사용)")
    parser.add_argument("--save_as_video", action="store_true",
                        help="크롭된 프레임들을 비디오로 저장 (원본 비디오 덮어쓰기)")
    parser.add_argument("--dry_run", action="store_true",
                        help="실제로 파일을 생성하지 않고 정보만 출력")
    parser.add_argument("--video_step", type=int, default=1,
                        help="k step마다 하나씩 비디오 선택 (예: k=2 -> 1,3,5번째 비디오만 처리, 기본값: 1)")
    
    args = parser.parse_args()
    
    # 확인
    if not args.dry_run:
        if args.save_as_video:
            response = input(f"\n경고: {args.data_path}의 비디오 파일들이 얼굴 크롭 후 덮어쓰기됩니다.\n"
                            f"계속하시겠습니까? (yes/no): ")
        else:
            response = input(f"\n경고: {args.output_path}에 이미지 파일들이 생성됩니다.\n"
                            f"계속하시겠습니까? (yes/no): ")
        if response.lower() != 'yes':
            print("취소되었습니다.")
            exit(0)
    
    extract_frames_from_dataset(
        base_path=args.data_path,
        output_base_path=args.output_path,
        fps_interval=args.fps_interval,
        dry_run=args.dry_run,
        crop_face=args.crop_face,
        save_as_video=args.save_as_video,
        video_step=args.video_step
    )

