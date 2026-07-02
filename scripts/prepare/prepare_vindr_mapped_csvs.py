"""
Build 3-class mapped CSV from VinDR-CXR COCO-style annotations.

Inputs:
1) annotations/instances_train.json
2) annotations/instances_val.json

Outputs:
- vindr_3class_mapped_<policy>.csv
- vindr_3class_mapped_<policy>_summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


LABEL_NAMES = ["CHF", "Normal", "Pneumonia"]
LABEL_TO_INT = {"CHF": 0, "Normal": 1, "Pneumonia": 2}
VALID_POLICIES = {"priority", "exclusive", "clean_strict"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare VinDR-CXR 3-class mapped CSV from COCO annotations."
    )
    parser.add_argument(
        "--vindr-dir",
        type=str,
        default="vinDR-cxr",
        help="VinDR-CXR package root.",
    )
    parser.add_argument(
        "--annotations-dir",
        type=str,
        default="annotations",
        help="Annotations subdir under --vindr-dir.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default="images",
        help="Images subdir under --vindr-dir.",
    )
    parser.add_argument(
        "--train-json",
        type=str,
        default="instances_train.json",
        help="Train annotation JSON filename under --annotations-dir.",
    )
    parser.add_argument(
        "--val-json",
        type=str,
        default="instances_val.json",
        help="Val annotation JSON filename under --annotations-dir.",
    )
    parser.add_argument(
        "--mapping-policy",
        type=str,
        default="exclusive",
        choices=sorted(list(VALID_POLICIES)),
        help="Mapping strategy: priority | exclusive | clean_strict.",
    )
    parser.add_argument(
        "--chf-labels",
        type=str,
        default="Cardiomegaly",
        help="Comma-separated category names mapped to CHF.",
    )
    parser.add_argument(
        "--pneumonia-labels",
        type=str,
        default="Consolidation,Lung Opacity,Infiltration",
        help="Comma-separated category names mapped to Pneumonia.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="",
        help="Output CSV path. Empty => auto name under --vindr-dir.",
    )
    parser.add_argument(
        "--out-summary",
        type=str,
        default="",
        help="Output summary JSON path. Empty => auto name under --vindr-dir.",
    )
    return parser.parse_args()


def parse_label_set(s: str) -> Set[str]:
    out = set()
    for x in str(s).split(","):
        v = x.strip()
        if v:
            out.add(v)
    return out


def map_3class(
    labels: Set[str],
    policy: str,
    chf_labels: Set[str],
    pna_labels: Set[str],
) -> Optional[int]:
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown mapping policy: {policy}")

    is_chf = any(lb in chf_labels for lb in labels)
    is_pna = any(lb in pna_labels for lb in labels)
    is_normal = len(labels) == 0

    if policy == "priority":
        if is_chf:
            return LABEL_TO_INT["CHF"]
        if is_pna:
            return LABEL_TO_INT["Pneumonia"]
        if is_normal:
            return LABEL_TO_INT["Normal"]
        return None

    if policy == "exclusive":
        hits = int(is_chf) + int(is_pna) + int(is_normal)
        if hits != 1:
            return None
        if is_chf:
            return LABEL_TO_INT["CHF"]
        if is_pna:
            return LABEL_TO_INT["Pneumonia"]
        return LABEL_TO_INT["Normal"]

    # clean_strict:
    # - Normal: no annotated abnormal findings
    # - CHF/Pneumonia: all labels must stay inside that target family
    if is_normal:
        return LABEL_TO_INT["Normal"]
    if labels and labels.issubset(chf_labels):
        return LABEL_TO_INT["CHF"]
    if labels and labels.issubset(pna_labels):
        return LABEL_TO_INT["Pneumonia"]
    return None


def load_coco_split(
    split: str,
    ann_path: Path,
    vindr_root: Path,
    images_dir_name: str,
    policy: str,
    chf_labels: Set[str],
    pna_labels: Set[str],
) -> Tuple[list, dict]:
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation JSON not found: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", []) or []
    anns = data.get("annotations", []) or []
    cats = data.get("categories", []) or []

    id_to_cat = {int(c.get("id")): str(c.get("name", "")).strip() for c in cats}
    image_to_file = {int(img.get("id")): str(img.get("file_name", "")).strip() for img in images}
    labels_by_image: Dict[int, Set[str]] = {int(img.get("id")): set() for img in images}

    ann_cat_counter = Counter()
    dropped = Counter()
    for ann in anns:
        image_id = int(ann.get("image_id"))
        cat_id = int(ann.get("category_id"))
        cat_name = id_to_cat.get(cat_id, "")
        if not cat_name:
            dropped["unknown_category_id"] += 1
            continue
        if image_id not in labels_by_image:
            dropped["unknown_image_id"] += 1
            continue
        labels_by_image[image_id].add(cat_name)
        ann_cat_counter[cat_name] += 1

    rows = []
    mapped_counter = Counter()
    for image_id, file_name in image_to_file.items():
        if not file_name:
            dropped["missing_file_name"] += 1
            continue

        labels = labels_by_image.get(image_id, set())
        mapped = map_3class(labels, policy=policy, chf_labels=chf_labels, pna_labels=pna_labels)
        if mapped is None:
            dropped["unmapped_by_policy"] += 1
            continue

        rel_path = (Path(images_dir_name) / split / file_name).as_posix()
        abs_path = vindr_root / rel_path
        if not abs_path.exists():
            dropped["missing_image_file"] += 1
            continue

        label_name = LABEL_NAMES[mapped]
        rows.append(
            {
                "split": split,
                "image_id": str(image_id),
                "image_file": file_name,
                "image_path": rel_path,
                "label": int(mapped),
                "label_name": label_name,
                "raw_labels": "|".join(sorted(list(labels))),
                "n_raw_labels": int(len(labels)),
                "matched_chf": bool(any(lb in chf_labels for lb in labels)),
                "matched_pneumonia": bool(any(lb in pna_labels for lb in labels)),
            }
        )
        mapped_counter[label_name] += 1

    stats = {
        "split": split,
        "ann_path": str(ann_path),
        "images_total": len(images),
        "annotations_total": len(anns),
        "categories": sorted(list(set(id_to_cat.values()))),
        "annotation_count_per_category": dict(ann_cat_counter),
        "mapped_rows": len(rows),
        "mapped_label_distribution": dict(mapped_counter),
        "dropped": dict(dropped),
    }
    return rows, stats


def main():
    args = parse_args()
    vindr_root = Path(args.vindr_dir)
    if not vindr_root.is_absolute():
        vindr_root = PROJECT_ROOT / vindr_root
    ann_dir = vindr_root / args.annotations_dir

    chf_labels = parse_label_set(args.chf_labels)
    pna_labels = parse_label_set(args.pneumonia_labels)
    overlap = sorted(list(chf_labels & pna_labels))

    all_rows = []
    split_stats = []
    for split, ann_name in [("train", args.train_json), ("val", args.val_json)]:
        rows, stats = load_coco_split(
            split=split,
            ann_path=ann_dir / ann_name,
            vindr_root=vindr_root,
            images_dir_name=args.images_dir,
            policy=args.mapping_policy,
            chf_labels=chf_labels,
            pna_labels=pna_labels,
        )
        all_rows.extend(rows)
        split_stats.append(stats)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values(by=["split", "image_id"]).reset_index(drop=True)

    if args.out_csv.strip():
        out_csv = Path(args.out_csv)
        if not out_csv.is_absolute():
            out_csv = PROJECT_ROOT / out_csv
    else:
        out_csv = vindr_root / f"vindr_3class_mapped_{args.mapping_policy}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")

    if args.out_summary.strip():
        out_summary = Path(args.out_summary)
        if not out_summary.is_absolute():
            out_summary = PROJECT_ROOT / out_summary
    else:
        out_summary = vindr_root / f"vindr_3class_mapped_{args.mapping_policy}_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    all_counter = Counter(df["label_name"].tolist()) if not df.empty else Counter()
    summary = {
        "mapping_policy": args.mapping_policy,
        "vindr_dir": str(vindr_root),
        "annotations_dir": str(ann_dir),
        "images_dir": args.images_dir,
        "chf_labels": sorted(list(chf_labels)),
        "pneumonia_labels": sorted(list(pna_labels)),
        "label_overlap_warning": overlap,
        "num_rows": int(len(df)),
        "label_distribution": dict(all_counter),
        "split_stats": split_stats,
        "output_csv": str(out_csv),
    }
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("VinDR-CXR 3-class mapping done")
    print(f"Policy      : {args.mapping_policy}")
    print(f"VinDR root  : {vindr_root}")
    print(f"Output CSV  : {out_csv}")
    print(f"Summary JSON: {out_summary}")
    if overlap:
        print(f"[WARN] Overlap labels in CHF/Pneumonia sets: {overlap}")
    if not df.empty:
        print("Class counts:")
        print(
            f"  CHF={all_counter.get('CHF', 0)}, "
            f"Normal={all_counter.get('Normal', 0)}, "
            f"Pneumonia={all_counter.get('Pneumonia', 0)}"
        )
    else:
        print("[WARN] No mapped rows were generated.")


if __name__ == "__main__":
    main()
