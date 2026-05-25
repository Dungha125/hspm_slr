#!/usr/bin/env python3
"""
Extract MediaPipe Holistic skeletons from videos to .npy [T, J, C].

Usage:
  python scripts/extract_skeletons.py --csv data/labels.csv --video-root data/videos \\
      --out data/skeletons --num-joints 67 --num-frames 120
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

# 67-joint layout: LH(21) + RH(21) + Face(15) + Body(10)
FACE_15_IDX = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379]
BODY_POSE_IDX = list(range(11)) + [23, 24, 25, 26, 27, 28, 29, 30]  # subset of 33 pose landmarks


def extract_frame(holistic, frame: np.ndarray, num_joints: int) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = holistic.process(rgb)

    def lm_to_arr(lm_list, n: int) -> np.ndarray:
        arr = np.zeros((n, 3), np.float32)
        if lm_list:
            for i, lm in enumerate(lm_list.landmark[:n]):
                arr[i] = [lm.x, lm.y, lm.z]
        return arr

    lh = lm_to_arr(res.left_hand_landmarks, 21)
    rh = lm_to_arr(res.right_hand_landmarks, 21)

    if num_joints == 42:
        return np.concatenate([lh, rh], axis=0)

    face = np.zeros((15, 3), np.float32)
    if res.face_landmarks:
        all_f = np.array([[lm.x, lm.y, lm.z] for lm in res.face_landmarks.landmark], np.float32)
        for j, fi in enumerate(FACE_15_IDX):
            face[j] = all_f[fi]

    body = np.zeros((10, 3), np.float32)
    if res.pose_landmarks:
        plm = res.pose_landmarks.landmark
        for j, pi in enumerate(BODY_POSE_IDX[:10]):
            body[j] = [plm[pi].x, plm[pi].y, plm[pi].z]

    if num_joints == 67:
        return np.concatenate([lh, rh, face, body], axis=0)

    # 143: hand+face(68)+pose(33)
    face68 = np.zeros((68, 3), np.float32)
    if res.face_landmarks:
        all_f = np.array([[lm.x, lm.y, lm.z] for lm in res.face_landmarks.landmark], np.float32)
        idx = np.linspace(0, len(all_f) - 1, 68).astype(int)
        face68 = all_f[idx]
    pose = np.zeros((33, 3), np.float32)
    if res.pose_landmarks:
        for j, lm in enumerate(res.pose_landmarks.landmark[:33]):
            pose[j] = [lm.x, lm.y, lm.z]
    return np.concatenate([lh, rh, face68, pose], axis=0)


def _resolve_video(videos_root: Path, vid: str) -> Path | None:
    """Find video file (VSL filenames or WLASL numeric IDs with zero-padding)."""
    candidates = [vid, Path(vid).name]
    stem = Path(vid).stem
    if stem != vid:
        candidates.append(stem)
    try:
        n = int(stem if stem.isdigit() else vid)
        candidates.extend([str(n).zfill(5), str(n).zfill(6)])
    except ValueError:
        pass
    seen: set[str] = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        p = videos_root / name
        if p.is_file():
            return p
        for ext in (".mp4", ".webm", ".mov", ".avi", ".mkv"):
            p2 = videos_root / f"{Path(name).stem}{ext}"
            if p2.is_file():
                return p2
    return None


def align_temporal(seq: list[np.ndarray], num_frames: int) -> np.ndarray:
    sk = np.stack(seq, axis=0)
    t = sk.shape[0]
    if t < num_frames:
        sk = np.concatenate([sk, np.repeat(sk[-1:], num_frames - t, axis=0)], axis=0)
    elif t > num_frames:
        idx = np.linspace(0, t - 1, num_frames).astype(int)
        sk = sk[idx]
    return sk.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--video-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--video-col", default="video")
    p.add_argument("--num-joints", type=int, default=67)
    p.add_argument("--num-frames", type=int, default=0, help="0 = keep native length")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip videos whose .npy already exists in --out",
    )
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    df.columns = [c.lower() for c in df.columns]
    vcol = args.video_col.lower()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if vcol not in df.columns:
        raise SystemExit(f"Column {vcol!r} not in CSV. Columns: {list(df.columns)}")

    if not hasattr(mp, "solutions"):
        raise SystemExit(
            "MediaPipe >= 0.10.31 removed mp.solutions (Holistic). Install a compatible build:\n"
            '  pip install "mediapipe>=0.10.14,<0.10.31"\n'
            "Recommended: pip install mediapipe==0.10.14"
        )
    mp_holistic = mp.solutions.holistic
    with mp_holistic.Holistic(static_image_mode=False, model_complexity=1) as holistic:
        for vid in tqdm(df[vcol].astype(str)):
            out_path = out_root / f"{Path(vid).stem}.npy"
            if args.skip_existing and out_path.is_file():
                continue
            vpath = _resolve_video(Path(args.video_root), vid)
            if vpath is None:
                continue
            cap = cv2.VideoCapture(str(vpath))
            frames = []
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(extract_frame(holistic, frame, args.num_joints))
            cap.release()
            if not frames:
                continue
            sk = align_temporal(frames, args.num_frames) if args.num_frames > 0 else np.stack(frames, 0)
            np.save(out_path, sk)
    print("Done:", out_root)


if __name__ == "__main__":
    main()
