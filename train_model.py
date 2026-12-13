"""Train and evaluate BoneAgeNet (ResNet-50 + sex embedding) on RSNA hand X-rays."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models import ResNet50_Weights

from preprocessing import augment_hand, load_boneage_csv, load_hand, to_model_tensor

ARTIFACTS_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ARTIFACTS_DIR / "bone_age_bundle.pkl"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_image_path(img_dir: Path, img_id: int | str) -> Path:
    clean_id = str(img_id).strip()
    if clean_id.endswith(".0"):
        clean_id = clean_id[:-2]
    for base in (img_dir, img_dir / img_dir.name):
        p = base / f"{clean_id}.png"
        if p.exists():
            return p
    return img_dir / f"{clean_id}.png"


class BoneAgeDataset(Dataset):
    """Yields (image_tensor, sex_tensor, normalized_boneage_target) with RAM caching."""

    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str | Path,
        size: int = 256,
        augment: bool = False,
        cache_in_memory: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.size = size
        self.augment = augment
        self.cache_in_memory = cache_in_memory
        self._cache: list[np.ndarray] | None = None
        if self.cache_in_memory and len(self.df) > 0:
            paths = [_resolve_image_path(self.img_dir, img_id) for img_id in self.df["id"]]
            with ThreadPoolExecutor(max_workers=6) as pool:
                self._cache = list(pool.map(lambda p: load_hand(p, size=self.size), paths))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        if self._cache is not None:
            img = self._cache[idx]
        else:
            img = load_hand(_resolve_image_path(self.img_dir, row["id"]), size=self.size)
        if self.augment:
            img = augment_hand(img)
        x = to_model_tensor(img)
        male = np.array([row["male"]], dtype=np.float32)
        target = np.float32(row["target"])
        return (
            torch.from_numpy(x).float(),
            torch.from_numpy(male).float(),
            torch.tensor(target, dtype=torch.float32),
        )


class BoneAgeNet(torch.nn.Module):
    """Pretrained ResNet-50 visual backbone fused with a sex representation branch."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.cnn = torchvision.models.resnet50(weights=weights)
        n = self.cnn.fc.in_features
        self.cnn.fc = torch.nn.Identity()
        self.sex = torch.nn.Linear(1, 32)
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(n + 32, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout * 0.5),
            torch.nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor, male: torch.Tensor) -> torch.Tensor:
        img_feat = self.cnn(x)
        sex_feat = torch.relu(self.sex(male))
        return self.head(torch.cat([img_feat, sex_feat], dim=1))


def evaluate_mae_months(
    pred_norm: np.ndarray,
    val_df: pd.DataFrame,
    mean: float,
    std: float,
) -> dict[str, float]:
    """Undo target normalization and compute MAE, MSE, R2, plus boys/girls MAE in months."""
    pred_months = pred_norm * std + mean
    actual = val_df["boneage"].values
    abs_err = np.abs(pred_months - actual)

    boys_mask = val_df["male"].values == 1.0
    girls_mask = val_df["male"].values == 0.0

    return {
        "overall_mae": round(float(mean_absolute_error(actual, pred_months)), 2),
        "mse": round(float(mean_squared_error(actual, pred_months)), 2),
        "r2": round(float(r2_score(actual, pred_months)), 4),
        "boys_mae": round(float(abs_err[boys_mask].mean()), 2) if boys_mask.any() else float("nan"),
        "girls_mae": round(float(abs_err[girls_mask].mean()), 2) if girls_mask.any() else float("nan"),
    }


def train_model(
    csv_path: str | Path = "data/boneage-training-dataset.csv",
    img_dir: str | Path = "data/boneage-training-dataset",
    subset_limit: int | None = 2000,
    epochs: int = 10,
    batch_size: int = 16,
    image_size: int = 256,
    lr: float = 2e-4,
    pretrained: bool = True,
) -> tuple[torch.nn.Module, pd.DataFrame, dict[str, list]]:
    """Train BoneAgeNet with target normalization, track train/val MAE/MSE/R2, and save pickle bundle."""
    torch.manual_seed(42)
    np.random.seed(42)

    df, _, _ = load_boneage_csv(csv_path)
    if subset_limit is not None and len(df) > subset_limit:
        df = df.sample(n=subset_limit, random_state=42).reset_index(drop=True)

    train_df, val_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df["male"]
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    # Compute normalization stats strictly on training split
    mean = float(train_df["boneage"].mean())
    std = float(train_df["boneage"].std()) or 1.0
    train_df["target"] = (train_df["boneage"] - mean) / std
    val_df["target"] = (val_df["boneage"] - mean) / std

    baseline_preds = np.full(len(val_df), mean, dtype=np.float32)
    baseline_mae = float(mean_absolute_error(val_df["boneage"].values, baseline_preds))
    baseline_mse = float(mean_squared_error(val_df["boneage"].values, baseline_preds))
    baseline_r2 = float(r2_score(val_df["boneage"].values, baseline_preds))
    print(
        f"[Split] Train: {len(train_df)} | Val: {len(val_df)} | "
        f"Mean-Baseline MAE: {baseline_mae:.2f} mo | MSE: {baseline_mse:.2f} | R2: {baseline_r2:.4f}"
    )

    train_ds = BoneAgeDataset(train_df, img_dir, size=image_size, augment=True, cache_in_memory=True)
    val_ds = BoneAgeDataset(val_df, img_dir, size=image_size, augment=False, cache_in_memory=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = get_device()
    model = BoneAgeNet(pretrained=pretrained).to(device)
    loss_fn = torch.nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_mae = float("inf")
    best_state = None
    best_train_stats = {"mae": baseline_mae, "mse": baseline_mse, "r2": 0.0}
    best_val_stats = {
        "overall_mae": baseline_mae,
        "mse": baseline_mse,
        "r2": baseline_r2,
        "boys_mae": baseline_mae,
        "girls_mae": baseline_mae,
    }
    history: dict[str, list] = {
        "epoch": [],
        "train_mae": [],
        "val_mae": [],
        "train_mse": [],
        "val_mse": [],
        "train_r2": [],
        "val_r2": [],
        "boys_mae": [],
        "girls_mae": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        train_pred_months = []
        train_true_months = []
        for x, male, y in train_loader:
            x, male, y = x.to(device), male.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(x, male).squeeze(-1)
            loss = loss_fn(preds, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            with torch.no_grad():
                train_pred_months.append((preds * std + mean).cpu().numpy())
                train_true_months.append((y * std + mean).cpu().numpy())

        scheduler.step()
        t_pred = np.concatenate(train_pred_months)
        t_true = np.concatenate(train_true_months)
        train_mae = round(float(mean_absolute_error(t_true, t_pred)), 2)
        train_mse = round(float(mean_squared_error(t_true, t_pred)), 2)
        train_r2 = round(float(r2_score(t_true, t_pred)), 4)

        model.eval()
        val_preds = []
        with torch.no_grad():
            for x, male, _ in val_loader:
                out = model(x.to(device), male.to(device)).squeeze(-1).cpu().numpy()
                val_preds.append(out)
        pred_norm = np.concatenate(val_preds)
        val_stats = evaluate_mae_months(pred_norm, val_df, mean, std)

        history["epoch"].append(epoch)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_stats["overall_mae"])
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_stats["mse"])
        history["train_r2"].append(train_r2)
        history["val_r2"].append(val_stats["r2"])
        history["boys_mae"].append(val_stats["boys_mae"])
        history["girls_mae"].append(val_stats["girls_mae"])

        if val_stats["overall_mae"] < best_val_mae:
            best_val_mae = val_stats["overall_mae"]
            best_train_stats = {"mae": train_mae, "mse": train_mse, "r2": train_r2}
            best_val_stats = val_stats
            best_state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch}/{epochs} | Train MAE: {train_mae:.2f} mo (R2: {train_r2:.4f}) | "
            f"Val MAE: {val_stats['overall_mae']:.2f} mo | MSE: {val_stats['mse']:.2f} | R2: {val_stats['r2']:.4f} "
            f"(Boys: {val_stats['boys_mae']:.2f}, Girls: {val_stats['girls_mae']:.2f})"
        )

    if best_state is not None:
        model.load_state_dict({k: v.float() for k, v in best_state.items()})

    metrics_df = pd.DataFrame(
        [
            {
                "Model": "Mean-Age Baseline",
                "Train MAE (mo)": round(baseline_mae, 2),
                "Val MAE (mo)": round(baseline_mae, 2),
                "Train MSE": round(baseline_mse, 2),
                "Val MSE": round(baseline_mse, 2),
                "Train R2": 0.0,
                "Val R2": round(baseline_r2, 4),
                "Boys MAE (mo)": None,
                "Girls MAE (mo)": None,
            },
            {
                "Model": "BoneAgeNet (ResNet-50 + Sex)",
                "Train MAE (mo)": best_train_stats["mae"],
                "Val MAE (mo)": best_val_stats["overall_mae"],
                "Train MSE": best_train_stats["mse"],
                "Val MSE": best_val_stats["mse"],
                "Train R2": best_train_stats["r2"],
                "Val R2": best_val_stats["r2"],
                "Boys MAE (mo)": best_val_stats["boys_mae"],
                "Girls MAE (mo)": best_val_stats["girls_mae"],
            },
        ]
    )
    print("\n=== Generalization Check (Best Validation Checkpoint) ===")
    print(metrics_df.to_string(index=False))

    bundle = {
        "model_state": best_state or {k: v.detach().cpu().half() for k, v in model.state_dict().items()},
        "arch": "resnet50",
        "mean": mean,
        "std": std,
        "image_size": image_size,
        "metrics": metrics_df.to_dict(orient="records"),
        "history": history,
    }
    with open(BUNDLE_PATH, "wb") as f:
        pickle.dump(bundle, f)

    size_mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    print(f"[Saved] Bundle -> {BUNDLE_PATH.name} ({size_mb:.2f} MB)")
    return model, metrics_df, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BoneAgeNet on RSNA Pediatric Bone Age.")
    parser.add_argument("--csv", type=str, default="data/boneage-training-dataset.csv")
    parser.add_argument("--img-dir", type=str, default="data/boneage-training-dataset")
    parser.add_argument("--subset", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    train_model(csv_path=args.csv, img_dir=args.img_dir, subset_limit=args.subset, epochs=args.epochs)
