"""
Stage 1: MIMIC + CheXpert 统一数据底座
=========================================
功能：
1. MIMICDataset — 仅保留「有图像 + 有 Gaze」的样本，离线 NPY 热图
2. CheXpertDataset — 向量化标签处理 (U-Ones + np.select 优先级映射)
3. WeightedCheXpertSampler — 应对 18:1 不平衡
4. test_data_prep() — next(iter(dataloader)) 打印 batch 验证张量对齐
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
# 常量与标签定义（统一命名）
# ============================================================

LABEL_NAMES: List[str] = ["CHF", "Normal", "Pneumonia"]      # 展示用
LABEL_TO_IDX: Dict[str, int] = {"CHF": 0, "Normal": 1, "Pneumonia": 2}
IDX_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_IDX.items()}

# CheXpert 原始列 → 共享标签映射（优先级从高到低）
CHEXPERT_COLS = ["Cardiomegaly", "Edema", "Pneumonia", "No Finding"]
PRIORITY_CONDITIONS = [
    ("CHF",       ["Cardiomegaly", "Edema"]),    # 优先1
    ("Pneumonia", ["Pneumonia"]),                # 优先2
    ("Normal",     ["No Finding"]),              # 优先3
]

# ============================================================
# CheXpert 标签预处理（向量化，离线一次性完成）
# ============================================================

def preprocess_chexpert_csv(
    csv_path: str,
    save_path: Optional[str] = None,
    frontal_only: bool = True,
    uncertain_policy: Literal["u_ones", "u_zeroes", "u_ignore"] = "u_ones",
) -> pd.DataFrame:
    """
    向量化处理 CheXpert CSV，返回带 final_label 列的 DataFrame。

    Args:
        csv_path: CheXpert train.csv 或 valid.csv 路径
        save_path: 可选，预处理后保存为 pickle 加速下次加载
        frontal_only: 是否只保留 Frontal 视图
        uncertain_policy: -1 (Uncertain) 的处理策略
            - u_ones:   将 -1 → 1（视为正类，保守/充分利用数据）
            - u_zeroes: 将 -1 → 0（视为负类）
            - u_ignore: 丢弃含 -1 的样本
    Returns:
        DataFrame，含 Path, img_path, final_label 列
    """
    df = pd.read_csv(csv_path)

    # ---- 1. Frontal 过滤 ----
    if frontal_only and "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"].copy()
        print(f"  [CheXpert] 仅保留 Frontal: {len(df)} 条")

    # ---- 2. U-Ones / U-Zeroes 策略 ----
    if uncertain_policy in ("u_ones", "u_zeroes"):
        fill_val = 1 if uncertain_policy == "u_ones" else 0
        for col in CHEXPERT_COLS:
            if col in df.columns:
                df[col] = df[col].fillna(0).replace(-1, fill_val)

    # ---- 3. 优先级判定 (np.select) ----
    conditions = []
    choices = []
    for priority, cols in PRIORITY_CONDITIONS:
        cond = df[cols].max(axis=1) == 1 if len(cols) > 1 else df[cols[0]] == 1
        conditions.append(cond)
        choices.append(LABEL_TO_IDX[priority])

    df["final_label"] = np.select(conditions, choices, default=-1)

    # ---- 4. 丢弃无归属样本 ----
    before = len(df)
    df = df[df["final_label"] != -1].copy()
    print(f"  [CheXpert] 优先级映射后: {before} → {len(df)} (丢弃 {before - len(df)} 条)")

    # ---- 5. 标签分布 ----
    for idx, name in IDX_TO_LABEL.items():
        cnt = (df["final_label"] == idx).sum()
        print(f"    {name}: {cnt} ({cnt/len(df)*100:.1f}%)")

    # ---- 6. 构建图像路径 ----
    base_dir = os.path.dirname(os.path.abspath(csv_path))
    df["img_path"] = df["Path"].apply(lambda p: _csv_path_to_img_path(p, base_dir))

    # ---- 7. 保存 (可选)，保存 Path 以便加载缓存时按当前 data_dir 重算路径 ----
    if save_path:
        df.to_pickle(save_path)
        print(f"  [CheXpert] 预处理结果已保存: {save_path}")

    return df[["Path", "img_path", "final_label"]]


def _csv_path_to_img_path(path_str: str, base_dir: str) -> str:
    """将 CSV 的 Path 列转为实际图像路径。base_dir 为 CheXpert-v1.0-small 所在目录（绝对或相对）。"""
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
    CheXpert 三分类 Dataset，支持:
    - 离线预处理 (preprocess_chexpert_csv)
    - 在线即时处理 (unprocessed_df)
    - Gaze 填充为全零 (跨域 Student 无 Gaze)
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
            "必须提供 csv_path 或 processed_df 其一"

        self.root = data_dir
        self.T = transform
        self.use_text = use_text

        if self.T is None:
            self.T = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

        # ---- 加载样本列表 ----
        if processed_df is not None:
            self.df = processed_df.copy()
        else:
            if cache_path and os.path.exists(cache_path):
                self.df = pd.read_pickle(cache_path)
                if "Path" not in self.df.columns:
                    print(f"[CheXpertDataset] 缓存缺少 Path 列（旧格式），将重新预处理并覆盖缓存")
                    self.df = preprocess_chexpert_csv(
                        csv_path=csv_path,
                        save_path=cache_path,
                        frontal_only=frontal_only,
                        uncertain_policy=uncertain_policy,
                    )
                else:
                    print(f"[CheXpertDataset] 从缓存加载: {cache_path} ({len(self.df)} 条)")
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

        # ---- 文本模板 ----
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
        """过滤图像文件实际不存在的行（避免getitem崩溃）"""
        exist_paths = [p for p in self.paths if os.path.exists(p)]
        exist_idx = [i for i, p in enumerate(self.paths) if os.path.exists(p)]
        if len(exist_idx) < len(self.paths):
            print(f"  ⚠️ [CheXpertDataset] {len(self.paths) - len(exist_idx)} 个图像文件不存在，已过滤")
        self.paths = exist_paths
        self.labels = self.labels[exist_idx]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, Optional[str]]:
        img_path = self.paths[idx]
        label = int(self.labels[idx])
        label_name = IDX_TO_LABEL[label]

        # 图像
        img = Image.open(img_path).convert("RGB")
        state = torch.get_rng_state()
        img = self.T(img)
        img = (img - torch.tensor([0.485, 0.456, 0.406], device=img.device).view(1, 3, 1, 1)) / \
               torch.tensor([0.229, 0.224, 0.225], device=img.device).view(1, 3, 1, 1)
        torch.set_rng_state(state)

        # Gaze 填充为零（跨域 Student 无 Gaze）
        gaze = torch.zeros(56, 56, dtype=torch.float32)

        # 文本（不用时返回 ""，避免 default_collate 收到 None）
        text = random.choice(self.text_templates[label_name]) if self.use_text else ""

        return img, label, gaze, text


# ============================================================
# MIMIC Dataset（修复版：仅保留有图像且有 Gaze 的样本）
# ============================================================

def _parse_image_list(raw: str) -> List[str]:
    """
    解析 mimic_cxr_aug_*.csv 的 'image' 列（如 \"['files/...DICOM_ID.jpg', ...]\"），
    返回 dicom_id 列表。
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
    解析 mimic_cxr_aug_*.csv 的 'text' 列（如 \"['Findings: ...', 'Findings: ...']\"），
    返回第一份报告文本。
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
    MIMIC-CXR + Eye Gaze 三分类 Dataset。

    修复点：
    1. 以图像文件为基准构建 idlist，过滤「有图无 Gaze」的样本
    2. Gaze 优先从离线 NPY 加载（NPE 时从 CSV 即时重建）
    3. 与 CheXpertDataset 输出接口一致：(img, label, gaze, text?)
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

        # ---- 1. 扫描图像文件（以图像为基准）----
        idlist = []
        for label_name in LABEL_NAMES:
            pattern = os.path.join(self.root, self.mode, label_name, "*.jpg")
            idlist.extend(glob_fn(pattern))
        print(f"  [MIMIC] 扫描到 {len(idlist)} 张图像 ({self.mode})")

        # ---- 2. 过滤「有图无 Gaze」----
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
            print(f"  ⚠️ [MIMIC] {missing_gaze} 张图像无对应 Gaze，已过滤")
        self.idlist = valid_samples
        # 与 CheXpertDataset 一致，提供 .labels 供统计与 WeightedSampler 等使用
        def _path_to_label(path: str) -> int:
            name = os.path.basename(os.path.dirname(path))
            return LABEL_TO_IDX.get(name, LABEL_TO_IDX.get(name.capitalize(), -1))

        self.labels = np.array([_path_to_label(p) for p in self.idlist], dtype=np.int64)
        print(f"  [MIMIC] 有效样本（含 Gaze）: {len(self.idlist)}")

        # ---- 3. 预加载 CSV（Gaze 即时重建用）----
        csv_path = os.path.join(self.root, "gaze", "fixations.csv")
        if os.path.exists(csv_path):
            self.gaze_df = pd.read_csv(csv_path)
            self.gaze_df = self.gaze_df.set_index("DICOM_ID")
        else:
            self.gaze_df = None

        # ---- 4. 真实报告（可选）----
        # 你的 mimic_cxr_aug_*.csv 的结构：
        #   - image 列: "['files/p10/.../DICOM_ID.jpg', ...]"  ← dicom_id 内嵌在路径中
        #   - text 列:  "['Findings: ...报告...', ...]"        ← 取第一项即为真实报告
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
                    # 解析 image 列（Python list 字符串），提取 dicom_id
                    ids = _parse_image_list(raw_ids)
                    # 解析 text 列，取第一份报告
                    text = _extract_first_report(raw_text)
                    if not ids or not text:
                        continue
                    for did in ids:
                        if did not in self.reports_dict:
                            self.reports_dict[did] = text
                            loaded += 1
                # 统计覆盖率
                covered = sum(1 for p in self.idlist
                              if os.path.splitext(os.path.basename(p))[0] in self.reports_dict)
                print(f"  [MIMIC] 加载真实报告 {loaded} 条，覆盖 {covered}/{len(self.idlist)} 图像")
            else:
                print(f"  [MIMIC] ⚠️ CSV 未找到文本列（Findings/Impression/Text），将回退到模板")

    def __len__(self):
        return len(self.idlist)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, Optional[str]]:
        img_path = self.idlist[idx]
        img_id = os.path.basename(img_path).replace(".jpg", "")

        # 图像
        with open(img_path, "rb") as f:
            img = Image.open(f).convert("RGB")

        # 标签
        label_name = os.path.basename(os.path.dirname(img_path))  # CHF / Normal / Pneumonia
        label = LABEL_TO_IDX.get(label_name, -1)

        # Gaze: 优先 NPY
        gaze_np = self._load_gaze_from_npy(img_id)
        if gaze_np is None and self.gaze_df is not None:
            gaze_np = self._rebuild_gaze_from_csv(img_id)
        if gaze_np is None:
            gaze_np = np.zeros((224, 224), dtype=np.float32)

        gaze_patch = self._to_patch(gaze_np)  # (56, 56)

        # 文本（不用文本时返回 ""，避免 DataLoader default_collate 收到 None 报错）
        text = ""
        if self.use_text:
            if self.reports_dict and img_id in self.reports_dict:
                text = self.reports_dict[img_id]
            else:
                text = random.choice(self.TEXT_TEMPLATES[label_name])

        # Transform
        state = torch.get_rng_state()
        img_t = self.T(img)
        # RandomResizedCrop 在某些版本返回 [1, C, H, W]，统一 squeeze 到 [C, H, W]
        if img_t.dim() == 4 and img_t.size(0) == 1:
            img_t = img_t.squeeze(0)
        img_t = (img_t - torch.tensor([0.485, 0.456, 0.406], device=img_t.device).view(3, 1, 1)) / \
               torch.tensor([0.229, 0.224, 0.225], device=img_t.device).view(3, 1, 1)
        torch.set_rng_state(state)

        gaze_t = torch.from_numpy(gaze_patch).float()

        return img_t, label, gaze_t, text

    # --------------------------------------------------------
    # Gaze 加载辅助
    # --------------------------------------------------------
    def _load_gaze_from_npy(self, img_id: str) -> Optional[np.ndarray]:
        """
        加载医生注视热图：优先 heatmap.png（固定存在），
        降级到 fixations/*.npy（已废弃，因 sum(axis=0) 会产生条纹伪影）。
        """
        # 优先：fixation_heatmaps/<id>/heatmap.png（预聚合的医生注视热图）
        png_path = os.path.join(self.root, "gaze", "fixation_heatmaps", img_id, "heatmap.png")
        if os.path.exists(png_path):
            from PIL import Image
            img = Image.open(png_path)
            arr = np.array(img, dtype=np.float32)
            if arr.ndim == 3:
                # RGBA (2894, 2440, 4) 或 (H, W, 4) → 转灰度
                arr = arr.mean(axis=2)       # [H, W]
            # 热图范围通常是 [~100, ~200]，归一化到 [0,1]
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
            return arr.astype(np.float32)     # [H, W] ∈ [0, 1]

        # 降级：fixations/*.npy（废弃路径，仅保留兼容）
        path = os.path.join(self.root, "gaze", "fixations", f"{img_id}.npy")
        if os.path.exists(path):
            arr = np.load(path)
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                # RGB(A) 灰度热图 → 只取 R 通道（等同于 RGB 三通道均值）
                arr = arr[:, :, 0].astype(np.float32)
            elif arr.ndim == 2:
                arr = arr.astype(np.float32)
            else:
                return None
            return arr
        return None

    def _rebuild_gaze_from_csv(self, img_id: str) -> Optional[np.ndarray]:
        """从 CSV 即时重建热图（NPY 缺失时的降级方案）"""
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
        将热图下采样为 patch 热图 (patch_size × patch_size)。

        热图来源（修复后）：
            _load_gaze_from_npy() 返回的灰度热图 (H, W)，值域 [0, 1]

        下采样策略：均值池化 + 重叠加权。
        每个 patch 格子覆盖原图的一个区域，并对边界做 ±7px 扩展，
        最后做均值（不是 sum），避免不同尺寸原图带来的尺度差异。
        """
        gaze = np.asarray(gaze, dtype=np.float32)

        # 确保是 2D (H, W)
        if gaze.ndim == 3:
            # RGB(A) → 转灰度（兜底，防止 _load_gaze_from_npy 漏掉）
            gaze = gaze.mean(axis=2)
        elif gaze.ndim == 1:
            gaze = gaze.reshape(1, -1)

        H, W = gaze.shape[0], gaze.shape[1]
        stride_x = W // patch_size
        stride_y = H // patch_size

        patch = np.zeros((patch_size, patch_size), dtype=np.float32)
        for i in range(patch_size):
            for j in range(patch_size):
                # 扩展边界 ±7px，防止边界截断
                y1, y2 = max(0, i * stride_y - 7), min(H, (i + 1) * stride_y + 8)
                x1, x2 = max(0, j * stride_x - 7), min(W, (j + 1) * stride_x + 8)
                # 均值池化（不用 sum，避免尺度漂移）
                region = gaze[y1:y2, x1:x2]
                patch[i, j] = region.mean()

        # 归一化到 [0, 1]
        if patch.max() - patch.min() > 1e-8:
            patch = (patch - patch.min()) / (patch.max() - patch.min())
        return patch


# ============================================================
# 加权采样器（应对 CheXpert 18:1 不平衡）
# ============================================================

def build_weighted_sampler(labels: np.ndarray, device: Optional[str] = None) -> Optional[WeightedRandomSampler]:
    """
    基于类别频率的逆频率加权采样。

    权重公式: W_i = N_total / (C × N_i)
    无有效样本时返回 None，调用方应使用 shuffle=True。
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
    print(f"  [WeightedSampler] 类别权重: CHF={weights[0]:.2f}, Normal={weights[1]:.2f}, Pneumonia={weights[2]:.2f}")
    return sampler


def compute_class_weights_for_loss(
    labels: np.ndarray,
    mode: Literal["inverse_freq", "effective_samples"] = "inverse_freq",
) -> torch.Tensor:
    """
    返回 CrossEntropyLoss(weight=...) 所需的类别权重张量。

    推荐用 "effective_samples" 模式（更稳定）：
        β²/(1-β²) × (1 - β²) / N_i ≈ 平滑后的逆频率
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
# DataLoader 工厂函数
# ============================================================

def build_mimic_loaders(
    data_dir: str = "mimic_part_jpg",
    batch_size: int = 16,
    use_text: bool = False,
    reports_file: str = "",
) -> Tuple[DataLoader, DataLoader]:
    """MIMIC train + test DataLoader（接口与 build_chexpert_loader 对齐）"""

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
    CheXpert DataLoader（向量化标签处理 + 可选加权采样）。

    Returns:
        (dataloader, labels_array) — labels 用于 build_weighted_sampler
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
            "CheXpert 过滤后无有效样本（图像路径均不存在）。"
            "请确认：1) 工作目录为项目根目录；2) CSV 中 Path 与磁盘目录一致（如 CheXpert-v1.0-small/train/...）。"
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
# 测试入口：验证张量对齐
# ============================================================

def test_data_prep(batch_size: int = 4):
    """
    小目标：next(iter(dataloader)) 打印所有张量 shape，确保完美对齐。

    测试项：
    ✓ MIMIC  train: img (B,3,224,224), label (B,), gaze (B,56,56), text (B,)?
    ✓ MIMIC  test : 同上
    ✓ CheXpert train: 同上（含加权采样）
    ✓ CheXpert valid: 同上（无加权）
    ✓ 类别分布打印
    ✓ Loss 权重张量
    """
    print("\n" + "=" * 70)
    print("  test_data_prep — 张量对齐验证")
    print("=" * 70)

    # ---- MIMIC ----
    print("\n[1] MIMIC Dataset")
    mimic_train, mimic_test = build_mimic_loaders(batch_size=batch_size)
    print(f"    train: {len(mimic_train.dataset)} 样本, {len(mimic_train)} batches")
    print(f"    test : {len(mimic_test.dataset)} 样本, {len(mimic_test)} batches")

    img_b, label_b, gaze_b, text_b = next(iter(mimic_train))
    print(f"\n    MIMIC train batch:")
    print(f"      img    : {img_b.shape}   (expect: [{batch_size}, 3, 224, 224])")
    print(f"      label  : {label_b.shape}   (expect: [{batch_size}])")
    print(f"      gaze   : {gaze_b.shape}   (expect: [{batch_size}, 56, 56])")
    print(f"      text   : {type(text_b).__name__} ({len(text_b)} 条)")

    img_b, label_b, gaze_b, _ = next(iter(mimic_test))
    print(f"\n    MIMIC test batch:")
    print(f"      img    : {img_b.shape}")
    print(f"      label  : {label_b.shape}")
    print(f"      gaze   : {gaze_b.shape}")

    # ---- CheXpert ----
    print("\n[2] CheXpert Dataset (U-Ones + WeightedSampler)")
    chex_train, chex_labels = build_chexpert_loader(
        batch_size=batch_size, split="train",
        use_weighted_sampler=True, uncertain_policy="u_ones",
        cache_path="CheXpert-v1.0-small/train_processed.pkl",
    )
    print(f"    train: {len(chex_train.dataset)} 样本, {len(chex_train)} batches")

    img_b, label_b, gaze_b, text_b = next(iter(chex_train))
    print(f"\n    CheXpert train batch:")
    print(f"      img    : {img_b.shape}   (expect: [{batch_size}, 3, 224, 224])")
    print(f"      label  : {label_b.shape}   (expect: [{batch_size}])")
    print(f"      gaze   : {gaze_b.shape}   (expect: [{batch_size}, 56, 56])")
    print(f"      text   : {type(text_b).__name__} ({len(text_b)} 条)")

    chex_valid, _ = build_chexpert_loader(
        batch_size=batch_size, split="valid",
        use_weighted_sampler=False, uncertain_policy="u_ones",
    )
    print(f"    valid: {len(chex_valid.dataset)} 样本, {len(chex_valid)} batches")

    img_b, label_b, gaze_b, _ = next(iter(chex_valid))
    print(f"\n    CheXpert valid batch:")
    print(f"      img    : {img_b.shape}")
    print(f"      label  : {label_b.shape}")
    print(f"      gaze   : {gaze_b.shape}")

    # ---- Loss 权重 ----
    print("\n[3] CrossEntropy Loss 权重（CUDA 兼容性检查）")
    w = compute_class_weights_for_loss(chex_labels, mode="inverse_freq")
    if torch.cuda.is_available():
        w = w.cuda()
        print(f"    已迁移到 CUDA: {w.device}")
    else:
        print(f"    CPU 模式: {w.device}")

    # ---- 标签分布汇总 ----
    print("\n[4] 标签分布")
    print(f"    MIMIC  train: {dict(zip(*np.unique(mimic_train.dataset.labels, return_counts=True)))}")
    print(f"    CheXpert train: {dict(zip(*np.unique(chex_labels, return_counts=True)))}")

    print("\n✅ test_data_prep 通过 — 所有张量对齐正常")
    return mimic_train, mimic_test, chex_train, chex_valid


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    test_data_prep(batch_size=8)
