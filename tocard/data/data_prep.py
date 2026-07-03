"""
Data preparation utilities for MIMIC-CXR and CheXpert.

This module defines dataset classes, label mapping, gaze loading, weighted
sampling, class-weight computation, and smoke tests for tensor alignment.
"""

from __future__ import annotations

import ast
import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image
from glob import glob as glob_fn
from typing import Optional, Tuple, List, Dict, Literal


# ============================================================
# Implementation note.
# ============================================================

LABEL_NAMES: List[str] = ["CHF", "Normal", "Pneumonia"]      # info 
LABEL_TO_IDX: Dict[str, int] = {"CHF": 0, "Normal": 1, "Pneumonia": 2}
IDX_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_IDX.items()}

# Dataset and label handling.
CHEXPERT_COLS = ["Cardiomegaly", "Edema", "Pneumonia", "No Finding"]
PRIORITY_CONDITIONS = [
    ("CHF",       ["Cardiomegaly", "Edema"]),    # info  1
    ("Pneumonia", ["Pneumonia"]),                # info  2
    ("Normal",     ["No Finding"]),              # info  3
]

# ============================================================
# Dataset and label handling.
# ============================================================

def preprocess_chexpert_csv(
    csv_path: str,
    save_path: Optional[str] = None,
    frontal_only: bool = True,
    uncertain_policy: Literal["u_ones", "u_zeroes", "u_ignore"] = "u_ones",
) -> pd.DataFrame:
    """
    # Implementation note.

    Args:
        # Implementation note.
        # Implementation note.
        # Implementation note.
        uncertain_policy: -1 (Uncertain) info 
            # Implementation note.
            # Implementation note.
            # Implementation note.
    Returns:
        # Implementation note.
    """
    df = pd.read_csv(csv_path)

    # Implementation note.
    if frontal_only and "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"].copy()
        print(f"  [CheXpert] info  Frontal: {len(df)} info ")

    # Implementation note.
    if uncertain_policy in ("u_ones", "u_zeroes"):
        fill_val = 1 if uncertain_policy == "u_ones" else 0
        for col in CHEXPERT_COLS:
            if col in df.columns:
                df[col] = df[col].fillna(0).replace(-1, fill_val)

    # Implementation note.
    conditions = []
    choices = []
    for priority, cols in PRIORITY_CONDITIONS:
        cond = df[cols].max(axis=1) == 1 if len(cols) > 1 else df[cols[0]] == 1
        conditions.append(cond)
        choices.append(LABEL_TO_IDX[priority])

    df["final_label"] = np.select(conditions, choices, default=-1)

    # Implementation note.
    before = len(df)
    df = df[df["final_label"] != -1].copy()
    print(f"  [CheXpert] Info: {before} → {len(df)} (info {before - len(df)} info)")

    # Implementation note.
    for idx, name in IDX_TO_LABEL.items():
        cnt = (df["final_label"] == idx).sum()
        print(f"    {name}: {cnt} ({cnt/len(df)*100:.1f}%)")

    # Implementation note.
    base_dir = os.path.dirname(os.path.abspath(csv_path))
    df["img_path"] = df["Path"].apply(lambda p: _csv_path_to_img_path(p, base_dir))

    # Implementation note.
    if save_path:
        df.to_pickle(save_path)
        print(f"  [CheXpert] Info: {save_path}")

    return df[["Path", "img_path", "final_label"]]


def _csv_path_to_img_path(path_str: str, base_dir: str) -> str:
    """Prepare dataset-related info rmation."""
    path_str = str(path_str).strip().replace("\\", "/")
    base_dir = os.path.abspath(base_dir)
    parts = path_str.split("/")
    if parts and (parts[0].startswith("CheXpert") or parts[0] == os.path.basename(base_dir)):
        return os.path.join(base_dir, *parts[1:])
    return os.path.join(base_dir, path_str)


# ============================================================
# CheXpert Dataset
# ============================================================

class CheXpertDataset(Dataset):
    """
    # Implementation note.
    - (preprocess_chexpert_csv)
    - (unprocessed_df)
    - gaze data(Student Gaze)
    """

    def __init__(
        self,
        csv_path: Optional[str] = None,
        processed_df: Optional[pd.DataFrame] = None,
        data_dir: str = "CheXpert-v1.0-small",
        split: str = "train",
        transform=None,
        use_text: bool = False,
        frontal_only: bool = True,
        uncertain_policy: Literal["u_ones", "u_zeroes", "u_ignore"] = "u_ones",
        cache_path: Optional[str] = None,
):
        assert csv_path is not None or processed_df is not None, \
            "Either csv_path or processed_df must be provided."

        self.root = data_dir
        self.T = transform
        self.use_text = use_text

        if self.T is None:
            self.T = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

        # Implementation note.
        if processed_df is not None:
            self.df = processed_df.copy()
        else:
            if cache_path and os.path.exists(cache_path):
                self.df = pd.read_pickle(cache_path)
                if "Path" not in self.df.columns:
                    print(f"[CheXpertDataset] cached Path column, info ")
                    self.df = preprocess_chexpert_csv(
                        csv_path=csv_path,
                        save_path=cache_path,
                        frontal_only=frontal_only,
                        uncertain_policy=uncertain_policy,
)
                else:
                    print(f"[CheXpertDataset] Info: {cache_path} ({len(self.df)} info)")
                    base_dir = os.path.abspath(self.root)
                    self.df["img_path"] = self.df["Path"].apply(lambda p: _csv_path_to_img_path(p, base_dir))
            else:
                self.df = preprocess_chexpert_csv(
                    csv_path=csv_path,
                    save_path=cache_path,
                    frontal_only=frontal_only,
                    uncertain_policy=uncertain_policy,
)

        self.paths = self.df["img_path"].tolist()
        self.labels = self.df["final_label"].values.astype(np.int64)
        self._exist_check()

        # Implementation note.
        self.text_templates = {
            "CHF": [
                "Patient reports shortness of breath and fatigue",
                "History of hypertension and heart disease",
                "Swelling in legs and abdomen noted",
            ],
            "Normal": [
                "Routine health checkup, no complaints",
                "Annual screening examination, no acute findings",
                "No respiratory or cardiac symptoms reported",
            ],
            "Pneumonia": [
                "Fever, cough with productive sputum",
                "Chest pain when breathing deeply",
                "Shortness of breath with exertion, possible pneumonia",
            ],
        }

    def _exist_check(self):
        """Implementation note."""
        exist_paths = [p for p in self.paths if os.path.exists(p)]
        exist_idx = [i for i, p in enumerate(self.paths) if os.path.exists(p)]
        if len(exist_idx) < len(self.paths):
            print(f"  ⚠️ [CheXpertDataset] {len(self.paths) - len(exist_idx)} info ")
        self.paths = exist_paths
        self.labels = self.labels[exist_idx]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, Optional[str]]:
        img_path = self.paths[idx]
        label = int(self.labels[idx])
        label_name = IDX_TO_LABEL[label]

        # Implementation note.
        img = Image.open(img_path).convert("RGB")
        state = torch.get_rng_state()
        img = self.T(img)
        img = (img - torch.tensor([0.485, 0.456, 0.406], device=img.device).view(1, 3, 1, 1)) / \
               torch.tensor([0.229, 0.224, 0.225], device=img.device).view(1, 3, 1, 1)
        torch.set_rng_state(state)

        # Model setup.
        gaze = torch.zeros(56, 56, dtype=torch.float32)

        # Implementation note.
        text = random.choice(self.text_templates[label_name]) if self.use_text else ""

        return img, label, gaze, text


# ============================================================
# Dataset and label handling.
# ============================================================

def _parse_image_list(raw: str) -> List[str]:
    """
    info  mimic_cxr_aug_*.csv info 'image' (info \"['files/...DICOM_ID.jpg',...]\"), 
    # Implementation note.
    """
    if not raw or str(raw).strip() in ("", "nan", "[]"):
        return []
    try:
        items = ast.literal_eval(raw)
        if isinstance(items, list):
            return [os.path.splitext(os.path.basename(p))[0] for p in items]
    except Exception:
        pass
    return []


def _extract_first_report(raw: str) -> str:
    """
    info  mimic_cxr_aug_*.csv info 'text' (info \"['Findings:...', 'Findings:...']\"), 
    # Implementation note.
    """
    if not raw or str(raw).strip() in ("", "nan", "[]"):
        return ""
    try:
        items = ast.literal_eval(raw)
        if isinstance(items, list) and len(items) > 0:
            first = str(items[0]).strip()
            if first and first.lower() not in ("", "nan", "[]"):
                return first
    except Exception:
        pass
    return ""


class MIMICGazeDataset(Dataset):
    """
    # Implementation note.

    # Implementation note.
    # Implementation note.
    # Implementation note.
    3. info  CheXpertDataset Info: (img, label, gaze, text,)
    """

    TEXT_TEMPLATES = {
        "CHF": [
            "Patient reports shortness of breath and fatigue",
            "History of hypertension and heart disease",
            "Swelling in legs and abdomen noted",
        ],
        "Normal": [
            "Routine health checkup, no complaints",
            "Annual screening examination, no acute findings",
            "No respiratory or cardiac symptoms reported",
        ],
        "Pneumonia": [
            "Fever, cough with productive sputum",
            "Chest pain when breathing deeply",
            "Shortness of breath with exertion, possible pneumonia",
        ],
    }

    def __init__(
        self,
        data_dir: str = "mimic_part_jpg",
        mode: str = "train",
        transform=None,
        use_text: bool = False,
        use_real_reports: bool = False,
        reports_file: Optional[str] = None,
):
        self.root = data_dir
        self.mode = mode
        self.T = transform
        self.use_text = use_text

        if self.T is None:
            self.T = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ])

        # Implementation note.
        idlist = []
        for label_name in LABEL_NAMES:
            pattern = os.path.join(self.root, self.mode, label_name, "*.jpg")
            idlist.extend(glob_fn(pattern))
        print(f"  [MIMIC] info {len(idlist)} ({self.mode})")

        # Implementation note.
        gaze_dir = os.path.join(self.root, "gaze", "fixations")
        valid_samples = []
        missing_gaze = 0
        for path in idlist:
            img_id = os.path.basename(path).replace(".jpg", "")
            gaze_path = os.path.join(gaze_dir, f"{img_id}.npy")
            if os.path.exists(gaze_path):
                valid_samples.append(path)
            else:
                missing_gaze += 1

        if missing_gaze > 0:
            print(f"  ⚠️ [MIMIC] {missing_gaze} missing gaze, info ")
        self.idlist = valid_samples
        # Dataset and label handling.
        def _path_to_label(path: str) -> int:
            name = os.path.basename(os.path.dirname(path))
            return LABEL_TO_IDX.get(name, LABEL_TO_IDX.get(name.capitalize(), -1))

        self.labels = np.array([_path_to_label(p) for p in self.idlist], dtype=np.int64)
        print(f"  [MIMIC] (missing gaze): {len(self.idlist)}")

        # Implementation note.
        csv_path = os.path.join(self.root, "gaze", "fixations.csv")
        if os.path.exists(csv_path):
            self.gaze_df = pd.read_csv(csv_path)
            self.gaze_df = self.gaze_df.set_index("DICOM_ID")
        else:
            self.gaze_df = None

        # Implementation note.
        # Dataset and label handling.
        # Implementation note.
        # Implementation note.
        self.reports_dict: Dict[str, str] = {}
        if use_real_reports and reports_file and os.path.exists(reports_file):
            reports_df = pd.read_csv(reports_file)
            text_col = next((c for c in reports_df.columns
                             if any(k in c.lower() for k in ["findings", "impression", "text"])), None)
            if text_col:
                loaded = 0
                for _, row in reports_df.iterrows():
                    raw_ids = row.get("image", "")
                    raw_text = row.get(text_col, "")
                    if not raw_ids or not raw_text:
                        continue
                    # Implementation note.
                    ids = _parse_image_list(raw_ids)
                    # Implementation note.
                    text = _extract_first_report(raw_text)
                    if not ids or not text:
                        continue
                    for did in ids:
                        if did not in self.reports_dict:
                            self.reports_dict[did] = text
                            loaded += 1
                # Implementation note.
                covered = sum(1 for p in self.idlist
                              if os.path.splitext(os.path.basename(p))[0] in self.reports_dict)
                print(f"  [MIMIC] info {loaded} info {covered}/{len(self.idlist)} info ")
            else:
                print(f"  [MIMIC] ⚠️ CSV (Findings/Impression/Text), info ")

    def __len__(self):
        return len(self.idlist)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, Optional[str]]:
        img_path = self.idlist[idx]
        img_id = os.path.basename(img_path).replace(".jpg", "")

        # Implementation note.
        with open(img_path, "rb") as f:
            img = Image.open(f).convert("RGB")

        # Implementation note.
        label_name = os.path.basename(os.path.dirname(img_path))  # CHF / Normal / Pneumonia
        label = LABEL_TO_IDX.get(label_name, -1)

        # Implementation note.
        gaze_np = self._load_gaze_from_npy(img_id)
        if gaze_np is None and self.gaze_df is not None:
            gaze_np = self._rebuild_gaze_from_csv(img_id)
        if gaze_np is None:
            gaze_np = np.zeros((224, 224), dtype=np.float32)

        gaze_patch = self._to_patch(gaze_np)  # (56, 56)

        # Implementation note.
        text = ""
        if self.use_text:
            if self.reports_dict and img_id in self.reports_dict:
                text = self.reports_dict[img_id]
            else:
                text = random.choice(self.TEXT_TEMPLATES[label_name])

        # Transform
        state = torch.get_rng_state()
        img_t = self.T(img)
        # Implementation note.
        if img_t.dim() == 4 and img_t.size(0) == 1:
            img_t = img_t.squeeze(0)
        img_t = (img_t - torch.tensor([0.485, 0.456, 0.406], device=img_t.device).view(3, 1, 1)) / \
               torch.tensor([0.229, 0.224, 0.225], device=img_t.device).view(3, 1, 1)
        torch.set_rng_state(state)

        gaze_t = torch.from_numpy(gaze_patch).float()

        return img_t, label, gaze_t, text

    # --------------------------------------------------------
    # Implementation note.
    # --------------------------------------------------------
    def _load_gaze_from_npy(self, img_id: str) -> Optional[np.ndarray]:
        """
        # Implementation note.
        info  fixations/*.npy(info  sum(axis=0) info).
        """
        # Implementation note.
        png_path = os.path.join(self.root, "gaze", "fixation_heatmaps", img_id, "heatmap.png")
        if os.path.exists(png_path):
            from PIL import Image
            img = Image.open(png_path)
            arr = np.array(img, dtype=np.float32)
            if arr.ndim == 3:
                # Implementation note.
                arr = arr.mean(axis=2)       # [H, W]
            # Implementation note.
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
            return arr.astype(np.float32)     # [H, W] ∈ [0, 1]

        # Implementation note.
        path = os.path.join(self.root, "gaze", "fixations", f"{img_id}.npy")
        if os.path.exists(path):
            arr = np.load(path)
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                # Implementation note.
                arr = arr[:,:, 0].astype(np.float32)
            elif arr.ndim == 2:
                arr = arr.astype(np.float32)
            else:
                return None
            return arr
        return None

    def _rebuild_gaze_from_csv(self, img_id: str) -> Optional[np.ndarray]:
        """Implementation note."""
        if img_id not in self.gaze_df.index:
            return None
        sub = self.gaze_df.loc[[img_id]].reset_index()
        gaze = np.zeros((224, 224), dtype=np.float32)
        for i, row in sub.iterrows():
            t = row["Time (in secs)"]
            if i > 0:
                t -= sub.iloc[i - 1]["Time (in secs)"]
            x = int(row["X_ORIGINAL"])
            y = int(row["Y_ORIGINAL"])
            if 0 <= y < 224 and 0 <= x < 224:
                gaze[y, x] = t
        # log normalize → [0,1]
        gaze = np.log(gaze + 0.01)
        if gaze.max() - gaze.min() > 0:
            gaze = (gaze - gaze.min()) / (gaze.max() - gaze.min())
        return gaze

    @staticmethod
    def _to_patch(gaze: np.ndarray, patch_size: int = 56) -> np.ndarray:
        """
        info  patch (patch_size × patch_size).

        # Implementation note.
            _load_gaze_from_npy() (H, W), info [0, 1]

        # Implementation note.
        # Implementation note.
        # Implementation note.
        """
        gaze = np.asarray(gaze, dtype=np.float32)

        # Implementation note.
        if gaze.ndim == 3:
            # Implementation note.
            gaze = gaze.mean(axis=2)
        elif gaze.ndim == 1:
            gaze = gaze.reshape(1, -1)

        H, W = gaze.shape[0], gaze.shape[1]
        stride_x = W // patch_size
        stride_y = H // patch_size

        patch = np.zeros((patch_size, patch_size), dtype=np.float32)
        for i in range(patch_size):
            for j in range(patch_size):
                # Implementation note.
                y1, y2 = max(0, i * stride_y - 7), min(H, (i + 1) * stride_y + 8)
                x1, x2 = max(0, j * stride_x - 7), min(W, (j + 1) * stride_x + 8)
                # Implementation note.
                region = gaze[y1:y2, x1:x2]
                patch[i, j] = region.mean()

        # Implementation note.
        if patch.max() - patch.min() > 1e-8:
            patch = (patch - patch.min()) / (patch.max() - patch.min())
        return patch


# ============================================================
# Dataset and label handling.
# ============================================================

def build_weighted_sampler(labels: np.ndarray, device: Optional[str] = None) -> Optional[WeightedRandomSampler]:
    """
    # Implementation note.

    Info: W_i = N_total / (C × N_i)
    info  None, info  shuffle=True.
    """
    labels = np.asarray(labels)
    if len(labels) == 0:
        return None
    class_counts = np.bincount(labels, minlength=3)
    total = len(labels)
    C = len(class_counts)
    weights = total / (C * class_counts + 1e-8)

    sample_weights = weights[labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=total,
        replacement=True,
)
    print(f"  [WeightedSampler] Info: CHF={weights[0]:.2f}, Normal={weights[1]:.2f}, Pneumonia={weights[2]:.2f}")
    return sampler


def compute_class_weights_for_loss(
    labels: np.ndarray,
    mode: Literal["inverse_freq", "effective_samples"] = "inverse_freq",
) -> torch.Tensor:
    """
    info  CrossEntropyLoss(weight=...) info .

    # Implementation note.
        β²/(1-β²) × (1 - β²) / N_i ≈ info 
    """
    class_counts = np.bincount(labels, minlength=3).astype(float)
    total = class_counts.sum()
    C = len(class_counts)

    if mode == "inverse_freq":
        weights = total / (C * class_counts + 1e-8)
    else:
        beta = 0.9999
        weights = (1 - beta) / (1 - beta ** class_counts + 1e-8)

    w = torch.FloatTensor(weights)
    print(f"  [LossWeights] {mode}: {dict(zip(LABEL_NAMES, w.tolist()))}")
    return w


# ============================================================
# Implementation note.
# ============================================================

def build_mimic_loaders(
    data_dir: str = "mimic_part_jpg",
    batch_size: int = 16,
    use_text: bool = False,
    reports_file: str = "",
) -> Tuple[DataLoader, DataLoader]:
    """Prepare dataset-related info rmation."""

    train_transform = transforms.Compose([
        transforms.RandomRotation((-5, 5)),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    use_real_reports = use_text and bool(reports_file)
    train_ds = MIMICGazeDataset(data_dir=data_dir, mode="train",
                                 transform=train_transform, use_text=use_text,
                                 use_real_reports=use_real_reports,
                                 reports_file=reports_file if use_real_reports else None)
    test_ds  = MIMICGazeDataset(data_dir=data_dir, mode="test",
                                 transform=val_transform,  use_text=use_text,
                                 use_real_reports=use_real_reports,
                                 reports_file=reports_file if use_real_reports else None)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                               shuffle=True, pin_memory=True, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                               shuffle=False, pin_memory=True, num_workers=0)
    return train_loader, test_loader


def build_chexpert_loader(
    data_dir: str = "CheXpert-v1.0-small",
    split: str = "train",
    batch_size: int = 16,
    use_text: bool = False,
    use_weighted_sampler: bool = True,
    uncertain_policy: Literal["u_ones", "u_zeroes", "u_ignore"] = "u_ones",
    cache_path: Optional[str] = None,
) -> Tuple[DataLoader, np.ndarray]:
    """
    # Implementation note.

    Returns:
        (dataloader, labels_array) — labels info  build_weighted_sampler
    """

    csv_path = os.path.join(data_dir, f"{split}.csv")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    ds = CheXpertDataset(
        csv_path=csv_path,
        data_dir=data_dir,
        split=split,
        transform=transform,
        use_text=use_text,
        uncertain_policy=uncertain_policy,
        cache_path=cache_path,
)

    if len(ds) == 0:
        raise FileNotFoundError(
            # Implementation note.
            "Info: 1) info ; 2) CSV cached Path column(info  CheXpert-v1.0-small/train/...)."
)

    labels = ds.labels
    sampler = build_weighted_sampler(labels) if (use_weighted_sampler and split == "train") else None

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        pin_memory=True,
        num_workers=0,
)
    return loader, labels


# ============================================================
# Implementation note.
# ============================================================

def test_data_prep(batch_size: int = 4):
    """
    Info: next(iter(dataloader)) info  shape, info .

    # Implementation note.
    ✓ MIMIC  train: img (B,3,224,224), label (B,), gaze (B,56,56), text (B,), 
    # Implementation note.
    # Implementation note.
    # Implementation note.
    # Implementation note.
    # Implementation note.
    """
    print("\n" + "=" * 70)
    print("  test_data_prep — info ")
    print("=" * 70)

    # ---- MIMIC ----
    print("\n[1] MIMIC Dataset")
    mimic_train, mimic_test = build_mimic_loaders(batch_size=batch_size)
    print(f"    train: {len(mimic_train.dataset)} Info, {len(mimic_train)} batches")
    print(f"    test: {len(mimic_test.dataset)} Info, {len(mimic_test)} batches")

    img_b, label_b, gaze_b, text_b = next(iter(mimic_train))
    print(f"\n    MIMIC train batch:")
    print(f"      img: {img_b.shape}   (expect: [{batch_size}, 3, 224, 224])")
    print(f"      label: {label_b.shape}   (expect: [{batch_size}])")
    print(f"      gaze: {gaze_b.shape}   (expect: [{batch_size}, 56, 56])")
    print(f"      text: {type(text_b).__name__} ({len(text_b)} info)")

    img_b, label_b, gaze_b, _ = next(iter(mimic_test))
    print(f"\n    MIMIC test batch:")
    print(f"      img: {img_b.shape}")
    print(f"      label: {label_b.shape}")
    print(f"      gaze: {gaze_b.shape}")

    # ---- CheXpert ----
    print("\n[2] CheXpert Dataset (U-Ones + WeightedSampler)")
    chex_train, chex_labels = build_chexpert_loader(
        batch_size=batch_size, split="train",
        use_weighted_sampler=True, uncertain_policy="u_ones",
        cache_path="CheXpert-v1.0-small/train_processed.pkl",
)
    print(f"    train: {len(chex_train.dataset)} Info, {len(chex_train)} batches")

    img_b, label_b, gaze_b, text_b = next(iter(chex_train))
    print(f"\n    CheXpert train batch:")
    print(f"      img: {img_b.shape}   (expect: [{batch_size}, 3, 224, 224])")
    print(f"      label: {label_b.shape}   (expect: [{batch_size}])")
    print(f"      gaze: {gaze_b.shape}   (expect: [{batch_size}, 56, 56])")
    print(f"      text: {type(text_b).__name__} ({len(text_b)} info)")

    chex_valid, _ = build_chexpert_loader(
        batch_size=batch_size, split="valid",
        use_weighted_sampler=False, uncertain_policy="u_ones",
)
    print(f"    valid: {len(chex_valid.dataset)} Info, {len(chex_valid)} batches")

    img_b, label_b, gaze_b, _ = next(iter(chex_valid))
    print(f"\n    CheXpert valid batch:")
    print(f"      img: {img_b.shape}")
    print(f"      label: {label_b.shape}")
    print(f"      gaze: {gaze_b.shape}")

    # Implementation note.
    print("\n[3] CrossEntropy Loss (CUDA info)")
    w = compute_class_weights_for_loss(chex_labels, mode="inverse_freq")
    if torch.cuda.is_available():
        w = w.cuda()
        print(f"    info  CUDA: {w.device}")
    else:
        print(f"    CPU Info: {w.device}")

    # Implementation note.
    print("\n[4] info ")
    print(f"    MIMIC  train: {dict(zip(*np.unique(mimic_train.dataset.labels, return_counts=True)))}")
    print(f"    CheXpert train: {dict(zip(*np.unique(chex_labels, return_counts=True)))}")

    print("\n✅ test_data_prep info — info ")
    return mimic_train, mimic_test, chex_train, chex_valid


# ============================================================
# Implementation note.
# ============================================================

if __name__ == "__main__":
    test_data_prep(batch_size=8)
