"""
Evaluate trained student models in a zero-shot cross-domain setting.

The script loads one or more checkpoints, runs inference on CheXpert without
fine-tuning, computes classification metrics, and writes JSON and text summaries.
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

# Implementation note.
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
# Implementation note.
# ============================================================
MODEL_POOL = {
    # Implementation note.
    "ablation_exp0_topo": {
        "path": "output/ablation/exp0__topo/exp0_topology_best_model.pth",
        "desc": "Topology Only (info  Regional)",
    },
    "ablation_exp1_regional": {
        "path": "output/ablation/exp1__regional/exp1_topology_best_model.pth",
        "desc": "Regional (info  CrossRegionInteraction)",
    },
    # Implementation note.
    "phase4_topo_flow": {
        "path": "output/phase4_topology_flow__with/topology_best_model.pth",
        # Implementation note.
    },
    "phase2_baseline_best": {
        "path": "output/phase2_student_baseline/best_auc.pth",
        # Implementation note.
    },
    # Implementation note.
    "phase3_distilled": {
        "path": "output/phase3_distillation/distilled_best_model.pth",
        # Implementation note.
    },
    "phase3_gaze_tri_pretrained": {
        "path": "output/phase3_distillation/teacher_gaze_tri/pretrained/distilled_best_model.pth",
        # Implementation note.
    },
}


# ============================================================
# Dataset and label handling.
# ============================================================

def build_student(
    model_path: str,
    device: torch.device,
    freeze_backbone: bool = True,
):
    """Prepare model-related info rmation."""
    model = StudentModel(
        backbone=BACKBONE,
        num_classes=NUM_CLASSES,
        pretrained=False,   # load checkpoint weights, info 
        freeze_backbone=freeze_backbone,
).to(device)

    abs_path = _ROOT / model_path
    if not abs_path.exists():
        raise FileNotFoundError(f"Info: {abs_path}")

    state = torch.load(abs_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  ⚠️ info  keys({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"  ⚠️ info  keys({len(unexpected)}): {unexpected[:5]}")

    model.eval()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Info: {total:,} (Info: {trainable:,})")
    return model


@torch.no_grad()
def inference_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str = "info ",
) -> tuple:
    """
    info  DataLoader (all_labels, all_probs, all_logits)
    """
    model.eval()
    all_labels = []
    all_probs = []
    all_logits = []

    for img, label, gaze, text in tqdm(loader, desc=desc, leave=False):
        img = img.to(device)
        # Implementation note.
        if img.dim() == 5 and img.size(1) == 1:
            img = img.squeeze(1)          # [B, 1, C, H, W] → [B, C, H, W]
        elif img.dim() == 4 and img.size(0) == 1:
            img = img.squeeze(0)         # [1, C, H, W] → [C, H, W]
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
    """Implementation note."""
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
    """Implementation note."""
    print(f"\n{'=' * 60}")
    print(f"  Info: {model_name}")
    print(f"  Info: {metrics['n_samples']:,}")
    print(f"{'=' * 60}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"  AUC (macro): {metrics['auc_macro']:.4f}  ± {metrics['auc_std']:.4f}")
    print(f"  Per-Class AUC:")
    for cls, a in metrics["auc_per_class"].items():
        print(f"    {cls:12s}: {a:.4f}")
    print(f"\n  Confusion Matrix (info =info =info):")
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
# Implementation note.
# ============================================================

def main():
    print("=" * 70)
    print("  Info: MIMIC data→ CheXpert data")
    print("=" * 70)

    # Implementation note.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] {device}")
    if device.type == "cuda":
        print(f"      {torch.cuda.get_device_name(0)}")

    # Implementation note.
    print(f"\n[INFO] info  CheXpert train...")
    chex_loader, chex_labels = build_chexpert_loader(
        data_dir=CHEXPERT_DIR,
        split="train",
        batch_size=BATCH_SIZE,
        use_text=False,
        use_weighted_sampler=False,   # info 
        uncertain_policy="u_ones",
        cache_path=None,   # disable pickle cache(numpy info)
)
    print(f"  CheXpert train: {len(chex_loader.dataset):,} Info, {len(chex_loader)} batches")
    print(f"  Info: {dict(zip(*np.unique(chex_labels, return_counts=True)))}")

    # Implementation note.
    print(f"\n[INFO] Info:")
    for key, info  in MODEL_POOL.items():
        exists = "[OK]" if (_ROOT / info ["path"]).exists() else "[--]"
        print(f"  {exists} {key:35s}  {info ['desc']}")

    # Implementation note.
    test_keys = [k for k, v in MODEL_POOL.items() if (_ROOT / v["path"]).exists()]
    if not test_keys:
        print("info ！")
        return

    print(f"\nInfo: {test_keys}")

    # Implementation note.
    all_results = {}
    for model_key in test_keys:
        info  = MODEL_POOL[model_key]
        print(f"\n{'─' * 60}")
        print(f"Info: {model_key}")
        print(f"Info: {info ['path']}")
        print(f"Info: {info ['desc']}")

        t0 = time.time()
        try:
            model = build_student(info ["path"], device)
        except FileNotFoundError as e:
            print(f"  [ERR] Info: {e}")
            continue
        except Exception as e:
            print(f"  [ERR] Info: {e}")
            continue

        labels, probs, logits = inference_on_loader(
            model, chex_loader, device,
            desc=f"[{model_key}] CheXpert data",
)
        metrics = compute_metrics(labels, probs, logits)
        elapsed = time.time() - t0

        metrics["elapsed_seconds"] = round(elapsed, 1)
        metrics["model_key"] = model_key
        metrics["model_path"] = info ["path"]
        metrics["model_desc"] = info ["desc"]

        all_results[model_key] = metrics
        print_metrics(metrics, f"{model_key} ({info ['desc']})")
        print(f"  Info: {elapsed:.1f}s  ({len(labels)/elapsed:.0f} info /info)")

        # Implementation note.
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Implementation note.
    save_dir = _ROOT / "output" / "cross_domain_chexpert"
    save_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = save_dir / "cross_domain_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Info: {json_path}")

    # Implementation note.
    summary_lines = ["\ninfo (CheXpert train, Zero-Shot)", "=" * 80]
    summary_lines.append(f"{'info ':30s} {'Acc':>7s} {'F1':>7s} {'AUC':>7s}  Per-Class AUC (CHF / Normal / Pneumonia)")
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
    print(f"✅ Info: {summary_path}")


if __name__ == "__main__":
    main()
