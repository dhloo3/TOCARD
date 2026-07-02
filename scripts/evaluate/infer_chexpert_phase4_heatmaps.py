"""
Run phase4 model inference on CheXpert and export attention heatmap comparisons.

For each class in ["CHF", "Normal", "Pneumonia"], randomly sample N images
from mapped 3-class CheXpert data, then save a comparison figure:
1) original image
2) attention heatmap
3) overlay (original + heatmap)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tocard.config import BACKBONE, NUM_CLASSES
from tocard.data.read_data import CheXpert3ClassDataset
from tocard.models.student_model import StudentModel


CLASS_NAMES = ["CHF", "Normal", "Pneumonia"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="CheXpert phase4 inference + attention heatmap visualization."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="output/phase4_topology_flow__with/topology_best_model.pth",
        help="Phase4 checkpoint path.",
    )
    parser.add_argument(
        "--chexpert-dir",
        type=str,
        default="CheXpert-v1.0-small",
        help="CheXpert root directory.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="valid",
        choices=["train", "valid"],
        help="CheXpert split.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=2,
        help="Random samples per class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/phase4_chexpert_heatmaps",
        help="Output directory.",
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


def build_model(model_path: str, device: torch.device) -> torch.nn.Module:
    model = StudentModel(
        backbone=BACKBONE,
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_backbone=True,
    ).to(device)

    ckpt_path = Path(model_path)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] Missing keys ({len(missing)}), e.g. {missing[:5]}")
    if unexpected:
        print(f"[WARN] Unexpected keys ({len(unexpected)}), e.g. {unexpected[:5]}")

    model.eval()
    print(f"[Model] Loaded: {ckpt_path}")
    return model


def build_dataset(chexpert_dir: str, split: str) -> CheXpert3ClassDataset:
    data_root = Path(chexpert_dir)
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )
    ds = CheXpert3ClassDataset(
        data_dir=str(data_root),
        split=split,
        transform=tfm,
        use_text=False,
        frontal_only=True,
    )
    print(f"[Data] split={split}, mapped_samples={len(ds)}")
    return ds


def sample_indices(ds: CheXpert3ClassDataset, k: int, seed: int) -> Dict[int, List[int]]:
    rng = random.Random(seed)
    by_class = {0: [], 1: [], 2: []}
    for idx, (_, label) in enumerate(ds.rows):
        if label in by_class:
            by_class[label].append(idx)

    selected = {}
    for c in [0, 1, 2]:
        pool = by_class[c]
        if not pool:
            selected[c] = []
            continue
        if len(pool) <= k:
            selected[c] = list(pool)
        else:
            selected[c] = rng.sample(pool, k)
    return selected


def _prepare_img(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4 and x.size(0) == 1:
        x = x.squeeze(0)  # [1,3,H,W] -> [3,H,W]
    if x.dim() == 3:
        x = x.unsqueeze(0)  # [3,H,W] -> [1,3,H,W]
    if x.dim() == 5 and x.size(1) == 1:
        x = x.squeeze(1)  # [B,1,3,H,W] -> [B,3,H,W]
    return x


@torch.no_grad()
def run_single(
    model: torch.nn.Module,
    img_t: torch.Tensor,
    device: torch.device,
):
    img_t = _prepare_img(img_t).to(device, non_blocking=True)
    logits, attn = model(img_t, return_attn=True, use_flow=True)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    pred = int(np.argmax(probs))

    attn_up = F.interpolate(attn, size=(224, 224), mode="bilinear", align_corners=False)
    attn_np = attn_up[0, 0].detach().cpu().numpy()
    attn_np = (attn_np - attn_np.min()) / (attn_np.max() - attn_np.min() + 1e-8)
    return pred, probs, attn_np


def draw_comparison(
    image_path: str,
    attn_np: np.ndarray,
    true_name: str,
    pred_name: str,
    pred_prob: float,
    save_path: Path,
):
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    img_np = np.asarray(img, dtype=np.float32) / 255.0

    cmap = plt.get_cmap("jet")
    heat_rgb = cmap(attn_np)[..., :3]
    overlay = np.clip(0.60 * img_np + 0.40 * heat_rgb, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=140)
    axes[0].imshow(img_np)
    axes[0].set_title(f"Original\nGT: {true_name}")
    axes[0].axis("off")

    hm = axes[1].imshow(attn_np, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Attention Heatmap\nPred: {pred_name} ({pred_prob:.3f})")
    axes[1].axis("off")
    cbar = fig.colorbar(hm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Attention Intensity", rotation=90)

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay (Original + Heatmap)")
    axes[2].axis("off")

    fig.suptitle(Path(image_path).name, fontsize=10)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}")

    model = build_model(args.model_path, device)
    ds = build_dataset(args.chexpert_dir, args.split)
    selected = sample_indices(ds, k=args.samples_per_class, seed=args.seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = Path(args.output_dir)
    if not out_base.is_absolute():
        out_base = PROJECT_ROOT / out_base
    out_dir = out_base / f"{args.split}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    print("\n[Selected Samples]")
    for c in [0, 1, 2]:
        cname = CLASS_NAMES[c]
        idx_list = selected[c]
        print(f"- {cname}: {len(idx_list)} samples")
        for rank, idx in enumerate(idx_list, start=1):
            image_path, label = ds.rows[idx]
            img_t, _, _ = ds[idx]

            pred, probs, attn_np = run_single(model, img_t, device)
            pred_name = CLASS_NAMES[pred]
            true_name = CLASS_NAMES[int(label)]
            pred_prob = float(probs[pred])

            save_name = f"{cname}_{rank}_{Path(image_path).stem}.png"
            save_path = out_dir / save_name
            draw_comparison(
                image_path=image_path,
                attn_np=attn_np,
                true_name=true_name,
                pred_name=pred_name,
                pred_prob=pred_prob,
                save_path=save_path,
            )

            rec = {
                "class_name": cname,
                "sample_rank": rank,
                "dataset_index": int(idx),
                "image_path": str(Path(image_path).resolve()),
                "output_path": str(save_path.resolve()),
                "true_label": true_name,
                "pred_label": pred_name,
                "pred_probs": {
                    CLASS_NAMES[i]: float(probs[i]) for i in range(3)
                },
            }
            records.append(rec)
            print(f"  [{rank}] image: {rec['image_path']}")
            print(f"      heatmap: {rec['output_path']}")

    summary = {
        "model_path": str(Path(args.model_path).resolve()),
        "chexpert_dir": str(Path(args.chexpert_dir).resolve()),
        "split": args.split,
        "samples_per_class": args.samples_per_class,
        "seed": args.seed,
        "output_dir": str(out_dir.resolve()),
        "records": records,
    }
    summary_path = out_dir / "selection_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n[Done]")
    print(f"Output directory: {out_dir.resolve()}")
    print(f"Summary JSON   : {summary_path.resolve()}")


if __name__ == "__main__":
    main()
