"""Aspect-preserving hand X-ray preprocessing and target normalization for RSNA Bone Age."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_boneage_csv(csv_path: str | Path) -> tuple[pd.DataFrame, float, float]:
    """Load training CSV (id, boneage, male) and normalize boneage target."""
    df = pd.read_csv(csv_path).drop_duplicates(subset=["id"]).reset_index(drop=True)
    df["id"] = df["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    df["male"] = df["male"].astype(float)
    mean = float(df["boneage"].mean())
    std = float(df["boneage"].std())
    std = std if std > 1e-6 else 1.0
    df["target"] = (df["boneage"] - mean) / std
    return df, mean, std


def pad_and_resize_hand(img: np.ndarray, size: int = 256) -> np.ndarray:
    """Pad a grayscale left-hand X-ray to a square first so proportions are preserved, then resize."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), dtype=np.uint8)
    y0 = (s - h) // 2
    x0 = (s - w) // 2
    pad[y0 : y0 + h, x0 : x0 + w] = img
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def load_hand(path: str | Path, size: int = 256) -> np.ndarray:
    """Load an X-ray image from disk, pad to square, and resize to (size, size)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read X-ray image: {path}")
    return pad_and_resize_hand(img, size=size)


def augment_hand(img: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply subtle rotation, shift, and brightness augmentation for X-ray robustness."""
    rng = rng or np.random.default_rng()
    h, w = img.shape
    angle = float(rng.uniform(-10.0, 10.0))
    tx = float(rng.uniform(-0.04 * w, 0.04 * w))
    ty = float(rng.uniform(-0.04 * h, 0.04 * h))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    mat[0, 2] += tx
    mat[1, 2] += ty
    warped = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    alpha = float(rng.uniform(0.9, 1.1))
    beta = float(rng.uniform(-10.0, 10.0))
    return np.clip(warped.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def to_model_tensor(img_gray: np.ndarray) -> np.ndarray:
    """Convert padded uint8 grayscale image to normalized 3-channel (3, H, W) float32 array."""
    scaled = img_gray.astype(np.float32) / 255.0
    rgb = np.stack([scaled, scaled, scaled], axis=-1)
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return norm.transpose(2, 0, 1).astype(np.float32)
