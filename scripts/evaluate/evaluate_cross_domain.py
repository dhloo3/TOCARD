"""
跨域泛化实验：MIMIC 训练 → CheXpert 零样本推理
=====================================================
功能：
  1. 加载任意一个已训练好的 Student 模型
  2. 在 CheXpert train 上做零样本推理（无微调）
  3. 计算 AUC / Accuracy / F1 / Per-Class AUC
  4. 支持批量对比多个模型

使用方式（项目根目录）：
  python evaluate_cross_domain.py

标签映射：
  CheXpert → MIMIC 三分类
    Cardiomegaly + Edema     → CHF (0)
    Pneumonia                 → Pneumonia (1)
    No Finding                → Normal (2)
"""

from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    roc_curve, auc, accuracy_score,
    f1_score, classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize

# 项目根目录
_ROOT = Path(__file__).parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_ROOT = PROJECT_ROOT

from tocard.config import (
    DATA_DIR, BATCH_SIZE, NUM_WORKERS,
    BACKBONE, NUM_CLASSES,
    DISTILL_TEACHER, STUDENT_WEIGHTS,
    CHEXPERT_DIR,
)
from tocard.data.data_prep import (
    build_chexpert_loader,
    LABEL_NAMES, LABEL_TO_IDX, IDX_TO_LABEL,
)
from tocard.models.student_model import StudentModel


# ============================================================
# 可用模型列表（手动添加路径即可）
# ============================================================
MODEL_POOL = {
    # --- Ablation 实验 ---
    "ablation_exp0_topo": {
        "path": "output/ablation/exp0__topo/exp0_topology_best_model.pth",
        "desc": "Topology Only (无 Regional)",
    },
    "ablation_exp1_regional": {
        "path": "output/ablation/exp1__regional/exp1_topology_best_model.pth",
        "desc": "Regional (有 CrossRegionInteraction)",
    },
    # --- Phase 4 完整模型 ---
    "phase4_topo_flow": {
        "path": "output/phase4_topology_flow__with/topology_best_model.pth",
        "desc": "Phase4 拓扑流蒸馏完整模型",
    },
    "phase2_baseline_best": {
        "path": "output/phase2_student_baseline/best_auc.pth",
        "desc": "Phase2 Student 基线最佳 AUC",
    },
    # --- Phase 3 蒸馏模型 ---
    "phase3_distilled": {
        "path": "output/phase3_distillation/distilled_best_model.pth",
        "desc": "Phase3 蒸馏模型",
    },
    "phase3_gaze_tri_pretrained": {
        "path": "output/phase3_distillation/teacher_gaze_tri/pretrained/distilled_best_model.pth",
        "desc": "Phase3 GazeTri 蒸馏预训练 Student",
    },
}


# ============================================================
# CheXpert 推理
# ============================================================

def build_student(
    model_path: str,
    device: torch.device,
    freeze_backbone: bool = True,
):
    """构建 Student 并加载权重。"""
    model = StudentModel(
        backbone=BACKBONE,
        num_classes=NUM_CLASSES,
        pretrained=False,   # 权重从 checkpoint 加载，不需要再预训练权重
        freeze_backbone=freeze_backbone,
    ).to(device)

    abs_path = _ROOT / model_path
    if not abs_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {abs_path}")

    state = torch.load(abs_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  ⚠️ 缺少 keys ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"  ⚠️ 多余 keys ({len(unexpected)}): {unexpected[:5]}")

    model.eval()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数: {total:,} (可训练: {trainable:,})")
    return model


@torch.no_grad()
def inference_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str = "推理",
) -> tuple:
    """
    在 DataLoader 上推理，返回 (all_labels, all_probs, all_logits)
    """
    model.eval()
    all_labels = []
    all_probs = []
    all_logits = []

    for img, label, gaze, text in tqdm(loader, desc=desc, leave=False):
        img = img.to(device)
        # 防御性 squeeze：CenterCrop/RandomResizedCrop 可能在某些版本返回 [1, C, H, W]
        if img.dim() == 5 and img.size(1) == 1:
            img = img.squeeze(1)          # [B, 1, C, H, W] → [B, C, H, W]
        elif img.dim() == 4 and img.size(0) == 1:
            img = img.squeeze(0)         # [1, C, H, W] → [C, H, W]（单样本退化）
        logits = model(img)              # [B, 3]
        probs = torch.softmax(logits, dim=1)
        all_labels.append(label.numpy())
        all_probs.append(probs.cpu().numpy())
        all_logits.append(logits.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    all_logits = np.concatenate(all_logits)
    return all_labels, all_probs, all_logits


def compute_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    y_logits: np.ndarray,
    label_names: list = None,
) -> dict:
    """计算所有分类指标。"""
    if label_names is None:
        label_names = LABEL_NAMES

    n_classes = y_probs.shape[1]
    y_pred = y_probs.argmax(axis=1)

    # Accuracy
    acc = accuracy_score(y_true, y_pred)

    # F1 (macro)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Per-class AUC
    gt_bin = label_binarize(y_true, classes=list(range(n_classes)))
    auc_per_class = {}
    auc_values = []
    for i in range(n_classes):
        if gt_bin[:, i].sum() == 0:
            auc_per_class[label_names[i]] = float("nan")
            auc_values.append(np.nan)
        else:
            fpr, tpr, _ = roc_curve(gt_bin[:, i], y_probs[:, i])
            a = auc(fpr, tpr)
            auc_per_class[label_names[i]] = round(float(a), 4)
            auc_values.append(a)

    auc_macro = float(np.nanmean(auc_values))
    auc_std = float(np.nanstd(auc_values))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    # Classification Report
    report = classification_report(
        y_true, y_pred, labels=list(range(n_classes)),
        target_names=label_names, output_dict=True, zero_division=0,
    )

    return {
        "accuracy": round(float(acc), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "auc_macro": round(auc_macro, 4),
        "auc_std": round(auc_std, 4),
        "auc_per_class": auc_per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "n_samples": int(len(y_true)),
    }


def print_metrics(metrics: dict, model_name: str):
    """打印指标到控制台。"""
    print(f"\n{'=' * 60}")
    print(f"  模型: {model_name}")
    print(f"  样本数: {metrics['n_samples']:,}")
    print(f"{'=' * 60}")
    print(f"  Accuracy     : {metrics['accuracy']:.4f}")
    print(f"  F1 (macro)   : {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"  AUC (macro)  : {metrics['auc_macro']:.4f}  ± {metrics['auc_std']:.4f}")
    print(f"  Per-Class AUC:")
    for cls, a in metrics["auc_per_class"].items():
        print(f"    {cls:12s}: {a:.4f}")
    print(f"\n  Confusion Matrix (行=真实, 列=预测):")
    cm = np.array(metrics["confusion_matrix"])
    header = "".join(f"{n:>10s}" for n in LABEL_NAMES)
    print(f"  {'':12s}{header}")
    for i, row in enumerate(cm):
        print(f"  {LABEL_NAMES[i]:12s}" + "".join(f"{v:>10d}" for v in row))
    print(f"\n  Per-Class Precision / Recall / F1:")
    for cls in LABEL_NAMES:
        r = metrics["classification_report"].get(cls, {})
        print(f"    {cls:12s}  P={r.get('precision',0):.3f}  R={r.get('recall',0):.3f}  F1={r.get('f1-score',0):.3f}  sup={r.get('support',0)}")


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 70)
    print("  跨域泛化实验: MIMIC 训练 → CheXpert 零样本推理")
    print("=" * 70)

    # --- 设备 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[设备] {device}")
    if device.type == "cuda":
        print(f"      {torch.cuda.get_device_name(0)}")

    # --- 加载 CheXpert ---
    print(f"\n[数据] 加载 CheXpert train (零样本推理，无微调)...")
    chex_loader, chex_labels = build_chexpert_loader(
        data_dir=CHEXPERT_DIR,
        split="train",
        batch_size=BATCH_SIZE,
        use_text=False,
        use_weighted_sampler=False,   # 推理不用加权采样
        uncertain_policy="u_ones",
        cache_path=None,   # 禁用 pickle 缓存（numpy 版本不兼容）
    )
    print(f"  CheXpert train: {len(chex_loader.dataset):,} 样本, {len(chex_loader)} batches")
    print(f"  标签分布: {dict(zip(*np.unique(chex_labels, return_counts=True)))}")

    # --- 选择要测试的模型 ---
    print(f"\n[模型] 可用模型列表:")
    for key, info in MODEL_POOL.items():
        exists = "[OK]" if (_ROOT / info["path"]).exists() else "[--]"
        print(f"  {exists} {key:35s}  {info['desc']}")

    # 默认测试所有存在的模型
    test_keys = [k for k, v in MODEL_POOL.items() if (_ROOT / v["path"]).exists()]
    if not test_keys:
        print("错误：没有任何模型文件存在！")
        return

    print(f"\n将测试以下模型: {test_keys}")

    # --- 批量推理 ---
    all_results = {}
    for model_key in test_keys:
        info = MODEL_POOL[model_key]
        print(f"\n{'─' * 60}")
        print(f"加载模型: {model_key}")
        print(f"路径: {info['path']}")
        print(f"描述: {info['desc']}")

        t0 = time.time()
        try:
            model = build_student(info["path"], device)
        except FileNotFoundError as e:
            print(f"  [ERR] 加载失败: {e}")
            continue
        except Exception as e:
            print(f"  [ERR] 加载失败: {e}")
            continue

        labels, probs, logits = inference_on_loader(
            model, chex_loader, device,
            desc=f"[{model_key}] CheXpert 推理",
        )
        metrics = compute_metrics(labels, probs, logits)
        elapsed = time.time() - t0

        metrics["elapsed_seconds"] = round(elapsed, 1)
        metrics["model_key"] = model_key
        metrics["model_path"] = info["path"]
        metrics["model_desc"] = info["desc"]

        all_results[model_key] = metrics
        print_metrics(metrics, f"{model_key} ({info['desc']})")
        print(f"  耗时: {elapsed:.1f}s  ({len(labels)/elapsed:.0f} 样本/秒)")

        # 释放显存
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- 保存结果 ---
    save_dir = _ROOT / "output" / "cross_domain_chexpert"
    save_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = save_dir / "cross_domain_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 结果已保存: {json_path}")

    # 汇总表
    summary_lines = ["\n跨域推理汇总 (CheXpert train, Zero-Shot)", "=" * 80]
    summary_lines.append(f"{'模型':30s} {'Acc':>7s} {'F1':>7s} {'AUC':>7s}  Per-Class AUC (CHF / Normal / Pneumonia)")
    summary_lines.append("-" * 80)
    for key, m in all_results.items():
        auc_c = m["auc_per_class"]
        summary_lines.append(
            f"{key:30s} "
            f"{m['accuracy']:7.4f} "
            f"{m['f1_macro']:7.4f} "
            f"{m['auc_macro']:7.4f}  "
            f"{auc_c.get('CHF',0):.4f} / {auc_c.get('Normal',0):.4f} / {auc_c.get('Pneumonia',0):.4f}"
        )
    summary_lines.append("=" * 80)

    summary_text = "\n".join(summary_lines)
    print(summary_text)

    summary_path = save_dir / "cross_domain_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")
    print(f"✅ 汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()
