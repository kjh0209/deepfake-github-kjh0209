# Deepfake Detection Pipeline (CLIP-based, images and videos)

A PyTorch pipeline for binary real/fake classification of face images and short videos, built for the AI Factory competition "AI detection models for countering deepfake crime" (딥페이크 범죄 대응을 위한 AI 탐지 모델 경진대회, aifactory.space task 9197, 2025). The repository covers data preprocessing (video splitting, frame sampling, RetinaFace face cropping), training of two CLIP ViT-B/32 based detectors, and the competition inference notebook.

## Context

Club project in Include, the KAIST AI club, 2025. The code was uploaded to GitHub in a single commit by kjh0209 after the competition ended (around 2025-11-24), so the commit history does not show who wrote which part.

## Task and data

- Task: given a mixed folder of images (jpg/png) and videos (mp4), predict `label` 0 (real) or 1 (fake) per file and write `submission.csv` with columns `filename,label`. The competition metric targeted in training is macro F1.
- Training data is not included in this repository (`data/`, `weights/` are git-ignored). `data_loader.py` expects the following public datasets under a root directory (default `./data_i`), split into `images/` and `videos/` subtrees:
  - DFD (Google/Jigsaw DeepFakeDetection): manipulated sequences labeled fake, original sequences labeled real
  - FaceForensics++ (c23): `original` real; `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `FaceShifter` fake
  - `kanzeus/realai-video-dataset` (Kaggle): `ai` fake, `real` real
  - Images only: Midjourney images (fake) and FFHQ faces (real)
- Splits: stratified 70/15/15 train/val/test (`random_state=42`). Real samples in the training split are oversampled with replacement to a 1:1 ratio.

## Pipeline

1. Video preparation
   - `preprocess_videos.py` splits videos longer than 5 s into 5 s segments.
   - `preprocess_videos_sampled.py` samples a fixed number of frames per clip (default 8), crops faces, and rebuilds a short face-only video.
   - `extract_frames_from_videos.py` extracts one frame per second (optionally face-cropped) into the `images/` tree, which turns the video datasets into an image dataset.
2. Face cropping and image cleanup
   - `preprocess_face_crop.py` detects faces with RetinaFace (`retina-face` package), enlarges the box by 1.3x, crops and resizes to 224x224, overwrites the file, and deletes images with no detected face (confidence threshold 0.9).
   - `preprocess_images_check.py` re-crops only images that are not yet 224x224.
   - `preprocess_images_center_crop.py` applies a center crop (default 80%) for already-aligned face datasets (Midjourney, FFHQ), without face detection.
   - `cleanup_non_cropped_images.py` removes any remaining image that is not 224x224.
3. Training
   - `train_selfi_lite.py` with `configs/selfi_lite_clip.yaml` (image model).
   - `train_gend_lite.py` with `configs/gend_lite_clip.yaml` (video model).
   - Both use AdamW, cosine annealing, `BCEWithLogitsLoss`, gradient clipping at 1.0, and early stopping on validation macro F1. After each epoch the decision threshold is searched on the validation set (0.10 to 0.85, step 0.05) and stored in the checkpoint as `best_threshold`.
4. Inference and submission (`task.ipynb`)
   - Images: RetinaFace crop when a face is found, CLIP normalization, sigmoid, compare with the stored threshold.
   - Videos: 8 uniformly spaced frames, per-frame face crop, mean of per-frame probabilities, then threshold.
   - The submitted notebook uses the SELFI-lite image model for both images and videos.
   - `task_retinaface_cells.py` holds the notebook cell variants used while switching face detection from dlib to RetinaFace.

## Models

Models are built from YAML configs through a small registry (`models/builder.py`, `models/register.py`).

| Model | File | Input | Architecture |
|---|---|---|---|
| SELFI-lite | `models/networks/selfi_lite.py` | single 224x224 face crop | CLIP ViT-B/32 (open_clip, OpenAI weights, fine-tuned) features concatenated with a frozen ResNet-50 identity encoder (`id_encoder.py`), followed by a 3-layer MLP head |
| GenD-lite | `models/networks/gend_lite.py` | 8 frames per clip | Shared CLIP ViT-B/32 frame encoder, temporal pooling (mean in the config; max and attention are implemented), MLP head. An LSTM variant (`GenDLiteLSTM`) is also defined |

`models/networks/` also contains Xception, EfficientNet, HRNet and pose-ResNet backbones carried over from an earlier baseline codebase. They are registered but no config or training script in this repository uses them, so this repository does not contain a backbone comparison.

## How to run

Python 3.10, CUDA 12.6 was the target environment (see `requirements.txt`).

```bash
pip install -r requirements.txt

# 1. Prepare videos and frames (paths are examples)
python preprocess_videos.py --data_path ./data_i
python extract_frames_from_videos.py --data_path ./data_i --output_path ./data_i/images --crop_face
python preprocess_face_crop.py --data_path ./data_i/images
python preprocess_images_center_crop.py --data_path ./data_i/images/midjourney
python preprocess_images_center_crop.py --data_path ./data_i/images/ffhq
python cleanup_non_cropped_images.py --data_path ./data_i/images --dry-run

# 2. Train
python train_selfi_lite.py --config configs/selfi_lite_clip.yaml --data_path ./data_i --gpu 0
python train_gend_lite.py  --config configs/gend_lite_clip.yaml  --data_path ./data_i --gpu 0
```

Several preprocessing scripts overwrite or delete files in place; `extract_frames_from_videos.py` asks for confirmation and most scripts accept `--dry_run` (or `--dry-run`). Checkpoints are written to `weights/selfi_lite/` and `weights/gend_lite/`. `NUM_EPOCHS` is set to 1 in both configs and has to be raised for a real run.

To reproduce the submission, put a checkpoint in `weights/selfi_lite/`, put test files in `./data/`, and run `task.ipynb`. The final cell reads the competition key from the `AIF_SUBMIT_KEY` environment variable.

## Results

The repository contains no training logs or evaluation outputs, so no accuracy or F1 numbers are reported here. The only recorded run is the notebook output in `task.ipynb`: it loaded `checkpoint_epoch_018.pth` with a validation-tuned threshold of 0.35 and ran CPU inference on a 16-file sample at about 60 s per file. The leaderboard score is not recorded in the repository.

## Limitations and what I learned

These come from reading the code as it stands.

- Data leakage risk: frames extracted from the same video, and 5 s segments of the same source video, are split into train/val/test at the file level. Validation scores can therefore overstate generalization to unseen identities and videos. Splitting by source video or identity would be the fix.
- The "ArcFace" identity encoder is an ImageNet-pretrained ResNet-50 unless `checkpoint_path` is set, and the config leaves it `null`. The identity branch therefore gives generic frozen ImageNet features, not face-identity embeddings.
- The augmentations listed in the YAML configs are not applied: the datasets are built with `transform=None` and fall back to resize and normalize. Real-class oversampling therefore duplicates identical samples.
- The same validation set is used for model selection, early stopping and threshold tuning, and the held-out test loader is created but never evaluated.
- Inference speed was a practical bottleneck: per-frame RetinaFace detection on CPU took about a minute per file in the recorded run. Batched or GPU face detection, or a lighter detector, would be needed under a time limit.
- A video model (GenD-lite) is implemented, but the final submission used the image model with frame averaging for videos, which ignores temporal artifacts.
