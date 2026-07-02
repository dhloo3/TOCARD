"""
Unified zero-shot evaluation entry (NIH / PadChest / VinDR-CXR).

Supports:
1) baseline
2) tta_prior_shift
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from tqdm import tqdm

# project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_ROOT = PROJECT_ROOT

from tocard.config import BACKBONE, BATCH_SIZE, NUM_CLASSES, NUM_WORKERS
from tocard.data.read_data import read_nih_3class, read_padchest_3class, read_vindr_3class
from tocard.models.student_model import StudentModel


LABEL_NAMES = ["CHF", "Normal", "Pneumonia"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified zero-shot evaluation for NIH ChestX-ray14 / PadChest / VinDR-CXR."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="nih",
        choices=["nih", "padchest", "vindr"],
        help="Target evaluation dataset.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="output/phase4_topology_flow__with/topology_best_model.pth",
        help="Path to trained student checkpoint (relative to project root or absolute).",
    )
    parser.add_argument(
        "--nih-dir",
        type=str,
        default="NIH ChestX-ray14",
        help="NIH root directory (contains Data.csv and images).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="data",
        help="Dataset split key for loader. Use 'data' for full Data.csv.",
    )
    parser.add_argument(
        "--csv-filename",
        type=str,
        default="Data.csv",
        help="CSV filename under dataset root.",
    )
    parser.add_argument(
        "--padchest-dir",
        type=str,
        default="PadChest_JPG2",
        help="PadChest package root.",
    )
    parser.add_argument(
        "--padchest-csv",
        type=str,
        default="padchest_3class_mapped_exclusive.csv",
        help="PadChest mapped CSV path (relative to --padchest-dir or absolute).",
    )
    parser.add_argument(
        "--vindr-dir",
        type=str,
        default="vinDR-cxr",
        help="VinDR-CXR root directory.",
    )
    parser.add_argument(
        "--vindr-csv",
        type=str,
        default="vindr_3class_mapped_exclusive.csv",
        help="VinDR mapped CSV path (relative to --vindr-dir or absolute).",
    )
    parser.add_argument(
        "--mapping-policy",
        type=str,
        default="priority",
        choices=["priority", "exclusive", "clean_strict"],
        help="3-class mapping strategy.",
    )
    parser.add_argument(
        "--eval-mode",
        type=str,
        default="baseline",
        choices=["baseline", "tta_prior_shift"],
        help="Evaluation mode.",
    )
    parser.add_argument(
        "--source-prior",
        type=str,
        default="0.75372,0.20550,0.04078",
        help="Source class prior for tta_prior_shift (CHF,Normal,Pneumonia).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help="DataLoader workers.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Use only first N samples for quick validation (0 = all).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="output/cross_domain_nih",
        help="Directory to save metrics.",
    )
    parser.add_argument(
        "--save-prefix",
        type=str,
        default="",
        help="Output file name prefix. Empty means auto by eval mode.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_float_list(s: str, expected_len: int | None = None) -> np.ndarray:
    arr = np.array([float(x.strip()) for x in str(s).split(",") if x.strip()], dtype=np.float64)
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(f"Expected {expected_len} values, got {len(arr)} from: {s}")
    return arr


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.clip(exp_z.sum(axis=1, keepdims=True), 1e-12, None)


def build_student(model_path: str, device: torch.device) -> torch.nn.Module:
    model = StudentModel(
        backbone=BACKBONE,
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_backbone=True,
    ).to(device)

    ckpt_path = Path(model_path)
    if not ckpt_path.is_absolute():
        ckpt_path = _ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] Missing keys ({len(missing)}), e.g. {missing[:5]}")
    if unexpected:
        print(f"[WARN] Unexpected keys ({len(unexpected)}), e.g. {unexpected[:5]}")

    model.eval()
    total = sum(p.numel() for p in model.parameters())
    print(f"[Model] Loaded checkpoint: {ckpt_path}")
    print(f"[Model] Params: {total:,}")
    return model


def build_loader(args, device: torch.device) -> DataLoader:
    max_samples = args.max_samples if args.max_samples > 0 else None
    if args.dataset == "nih":
        return read_nih_3class(
            batchsize=args.batch_size,
            data_dir=args.nih_dir,
            split=args.split,
            use_text=False,
            pin_memory=(device.type == "cuda"),
            csv_filename=args.csv_filename,
            mapping_policy=args.mapping_policy,
            num_workers=args.num_workers,
            max_samples=max_samples,
        )

    if args.dataset == "padchest":
        return read_padchest_3class(
            batchsize=args.batch_size,
            data_dir=args.padchest_dir,
            split=args.split,
            use_text=False,
            pin_memory=(device.type == "cuda"),
            csv_filename=args.padchest_csv,
            num_workers=args.num_workers,
            max_samples=max_samples,
        )

    return read_vindr_3class(
        batchsize=args.batch_size,
        data_dir=args.vindr_dir,
        split=args.split,
        use_text=False,
        pin_memory=(device.type == "cuda"),
        csv_filename=args.vindr_csv,
        num_workers=args.num_workers,
        max_samples=max_samples,
    )


def _prepare_img(img: torch.Tensor) -> torch.Tensor:
    if img.dim() == 5 and img.size(1) == 1:
        img = img.squeeze(1)  # [B,1,3,H,W] -> [B,3,H,W]
    elif img.dim() == 4 and img.size(0) == 1:
        img = img.squeeze(0)
    return img


@torch.no_grad()
def inference_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str = "NIH inference",
    use_tta: bool = False,
):
    all_labels = []
    all_probs = []
    all_logits = []

    for batch in tqdm(loader, desc=desc, leave=False):
        if len(batch) == 4:
            img, label, _, _ = batch
        else:
            img, label, _ = batch

        img = _prepare_img(img).to(device, non_blocking=True)
        logits = model(img)

        if use_tta:
            img_flip = torch.flip(img, dims=[3])
            logits_flip = model(img_flip)
            logits = 0.5 * (logits + logits_flip)

        probs = torch.softmax(logits, dim=1)
        all_labels.append(label.numpy())
        all_probs.append(probs.cpu().numpy())
        all_logits.append(logits.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_probs = np.concatenate(all_probs)
    y_logits = np.concatenate(all_logits)
    return y_true, y_probs, y_logits


def prior_shift_on_logits(
    logits: np.ndarray,
    source_prior: np.ndarray,
    eps: float = 1e-8,
) -> Dict:
    probs_before = softmax_np(logits)
    pred_prior_before = probs_before.mean(axis=0)
    bias = np.log(np.clip(source_prior, eps, 1.0)) - np.log(np.clip(pred_prior_before, eps, 1.0))
    logits_after = logits + bias.reshape(1, -1)
    probs_after = softmax_np(logits_after)
    return {
        "temperature": 1.0,
        "source_prior": source_prior.tolist(),
        "pred_prior_before": pred_prior_before.tolist(),
        "bias": bias.tolist(),
        "logits_after": logits_after,
        "probs_after": probs_after,
    }


def compute_metrics(y_true: np.ndarray, y_probs: np.ndarray, y_logits: np.ndarray) -> dict:
    n_classes = y_probs.shape[1]
    y_pred = y_probs.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    gt_bin = label_binarize(y_true, classes=list(range(n_classes)))
    auc_per_class = {}
    auc_values = []
    for i in range(n_classes):
        if gt_bin[:, i].sum() == 0:
            auc_per_class[LABEL_NAMES[i]] = float("nan")
            auc_values.append(np.nan)
            continue
        fpr, tpr, _ = roc_curve(gt_bin[:, i], y_probs[:, i])
        a = auc(fpr, tpr)
        auc_per_class[LABEL_NAMES[i]] = float(a)
        auc_values.append(a)

    auc_macro = float(np.nanmean(auc_values))
    auc_std = float(np.nanstd(auc_values))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(n_classes)),
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "auc_macro": float(auc_macro),
        "auc_std": float(auc_std),
        "auc_per_class": auc_per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "n_samples": int(len(y_true)),
    }


def enrich_metrics(metrics: Dict, probs: np.ndarray) -> Dict:
    pred = probs.argmax(axis=1)
    pred_counts = np.bincount(pred, minlength=3).astype(int).tolist()
    n = max(int(metrics["n_samples"]), 1)
    out = dict(metrics)
    out["pred_counts"] = pred_counts
    out["pred_ratios"] = [float(x) / float(n) for x in pred_counts]
    return out


def print_metrics(
    metrics: dict,
    eval_mode: str,
    dataset_name: str,
    fit_info: Optional[Dict] = None,
):
    print("\n" + "=" * 72)
    print(f"{dataset_name} Metrics ({eval_mode})")
    print("=" * 72)
    print(f"Samples        : {metrics['n_samples']:,}")
    print(f"Accuracy       : {metrics['accuracy']:.4f}")
    print(f"F1 (macro)     : {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted)  : {metrics['f1_weighted']:.4f}")
    print(f"AUC (macro)    : {metrics['auc_macro']:.4f} ± {metrics['auc_std']:.4f}")
    if "pred_ratios" in metrics:
        r = metrics["pred_ratios"]
        print(f"Pred Ratios    : CHF={r[0]:.3f}, Normal={r[1]:.3f}, Pneumonia={r[2]:.3f}")
    print("Per-class AUC  :")
    for name in LABEL_NAMES:
        v = metrics["auc_per_class"].get(name, float("nan"))
        print(f"  {name:10s}: {v:.4f}")
    if fit_info:
        print("Fit Info       :")
        print(f"  source_prior      : {fit_info.get('source_prior')}")
        print(f"  pred_prior_before : {fit_info.get('pred_prior_before')}")
        print(f"  bias              : {fit_info.get('bias')}")


def _resolve_save_prefix(args) -> str:
    if str(args.save_prefix).strip():
        return args.save_prefix.strip()
    ds = str(args.dataset).strip().lower()
    if args.eval_mode == "baseline":
        return f"phase4_{ds}_zeroshot"
    return f"phase4_{ds}_tta_prior_shift"


def save_outputs(args, metrics: dict, elapsed: float, fit_info: Optional[Dict] = None):
    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = _ROOT / save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    save_prefix = _resolve_save_prefix(args)
    result = {
        "task": "zeroshot_evaluation_unified",
        "dataset": args.dataset,
        "eval_mode": args.eval_mode,
        "model_path": args.model_path,
        "nih_dir": args.nih_dir,
        "padchest_dir": args.padchest_dir,
        "padchest_csv": args.padchest_csv,
        "vindr_dir": args.vindr_dir,
        "vindr_csv": args.vindr_csv,
        "split": args.split,
        "csv_filename": args.csv_filename,
        "mapping_policy": args.mapping_policy,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "max_samples": args.max_samples,
        "elapsed_seconds": round(elapsed, 2),
        "fit": fit_info if fit_info is not None else {},
        "metrics": metrics,
    }

    json_path = save_dir / f"{save_prefix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    txt_path = save_dir / f"{save_prefix}.txt"
    lines = [
        "Zero-shot unified evaluation",
        "=" * 72,
        f"dataset      : {args.dataset}",
        f"eval_mode    : {args.eval_mode}",
        f"model_path   : {args.model_path}",
        f"nih_dir      : {args.nih_dir}",
        f"padchest_dir : {args.padchest_dir}",
        f"padchest_csv : {args.padchest_csv}",
        f"vindr_dir    : {args.vindr_dir}",
        f"vindr_csv    : {args.vindr_csv}",
        f"split        : {args.split}",
        f"csv_filename : {args.csv_filename}",
        f"mapping      : {args.mapping_policy}",
        f"samples      : {metrics['n_samples']}",
        f"accuracy     : {metrics['accuracy']:.4f}",
        f"f1_macro     : {metrics['f1_macro']:.4f}",
        f"auc_macro    : {metrics['auc_macro']:.4f}",
    ]
    if fit_info:
        lines.extend(
            [
                f"source_prior      : {fit_info.get('source_prior')}",
                f"pred_prior_before : {fit_info.get('pred_prior_before')}",
                f"bias              : {fit_info.get('bias')}",
            ]
        )
    lines.append(f"elapsed_s    : {elapsed:.2f}")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n[Saved] {json_path}")
    print(f"[Saved] {txt_path}")


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}")

    loader = build_loader(args, device)
    ds = loader.dataset
    if isinstance(ds, Subset):
        base_len = len(ds.dataset)
        print(f"[Data] subset={len(ds)} / full_mapped={base_len}")
    else:
        print(f"[Data] mapped_samples={len(ds)}")
    print(f"[Data] batches={len(loader)}")

    model = build_student(args.model_path, device)

    t0 = time.time()
    fit_info = None
    dataset_name = {
        "nih": "NIH",
        "padchest": "PadChest",
        "vindr": "VinDR-CXR",
    }.get(args.dataset, str(args.dataset))

    if args.eval_mode == "baseline":
        y_true, y_probs, y_logits = inference_on_loader(
            model, loader, device, desc=f"{dataset_name} baseline inference", use_tta=False
        )
        metrics = compute_metrics(y_true, y_probs, y_logits)
        metrics = enrich_metrics(metrics, y_probs)
    else:
        y_true, _, y_logits_tta = inference_on_loader(
            model, loader, device, desc=f"{dataset_name} TTA inference", use_tta=True
        )
        source_prior = parse_float_list(args.source_prior, expected_len=3)
        source_prior = source_prior / np.clip(source_prior.sum(), 1e-12, None)
        fit = prior_shift_on_logits(y_logits_tta, source_prior=source_prior)
        y_probs_after = fit["probs_after"]
        y_logits_after = fit["logits_after"]
        metrics = compute_metrics(y_true, y_probs_after, y_logits_after)
        metrics = enrich_metrics(metrics, y_probs_after)
        fit_info = {
            "temperature": fit["temperature"],
            "source_prior": fit["source_prior"],
            "pred_prior_before": fit["pred_prior_before"],
            "bias": fit["bias"],
        }

    elapsed = time.time() - t0
    print_metrics(metrics, args.eval_mode, dataset_name=dataset_name, fit_info=fit_info)
    print(f"\n[Time] {elapsed:.1f}s ({metrics['n_samples'] / max(elapsed, 1e-6):.1f} samples/s)")
    save_outputs(args, metrics, elapsed, fit_info=fit_info)


if __name__ == "__main__":
    main()
