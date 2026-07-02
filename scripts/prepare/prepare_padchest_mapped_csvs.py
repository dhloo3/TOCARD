"""
Build 3-class mapped CSV from PadChest_JPG2 package.

Inputs:
1) annotation.json (split + image_path + report)
2) grounded_reports_20240819.json (structured labels + abnormal flags)

Outputs:
- padchest_3class_mapped_<policy>.csv
- padchest_3class_mapped_<policy>_summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


LABEL_NAMES = ["CHF", "Normal", "Pneumonia"]
LABEL_TO_INT = {"CHF": 0, "Normal": 1, "Pneumonia": 2}

CHF_LABELS = {
    "cardiomegaly",
    "hilar congestion",
    "vascular redistribution",
    "central vascular redistribution",
}

PNEUMONIA_PROXY_LABELS = {
    "infiltrates",
    "consolidation",
    "alveolar pattern",
    "air bronchogram",
}

VALID_POLICIES = {"priority", "exclusive", "clean_strict"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare PadChest 3-class mapped CSV using grounded labels."
    )
    parser.add_argument(
        "--padchest-dir",
        type=str,
        default="PadChest_JPG2",
        help="PadChest package root.",
    )
    parser.add_argument(
        "--annotation-file",
        type=str,
        default="annotation.json",
        help="Annotation JSON under --padchest-dir.",
    )
    parser.add_argument(
        "--grounded-file",
        type=str,
        default="grounded_reports_20240819.json",
        help="Grounded report JSON under --padchest-dir.",
    )
    parser.add_argument(
        "--images-subdir",
        type=str,
        default="PadChest_JPG2",
        help="Image subdir under --padchest-dir.",
    )
    parser.add_argument(
        "--mapping-policy",
        type=str,
        default="exclusive",
        choices=sorted(list(VALID_POLICIES)),
        help="Mapping strategy: priority | exclusive | clean_strict.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="",
        help="Output CSV path. Empty => auto name under --padchest-dir.",
    )
    parser.add_argument(
        "--out-summary",
        type=str,
        default="",
        help="Output summary JSON path. Empty => auto name under --padchest-dir.",
    )
    return parser.parse_args()


def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    s = str(v).strip().lower()
    return s in {"1", "true", "yes", "y", "t"}


def _norm_label(s: str) -> str:
    return str(s).strip().lower()


def _iter_labels(findings: Iterable[dict]) -> Set[str]:
    labels = set()
    for f in findings:
        for lb in f.get("labels", []) or []:
            n = _norm_label(lb)
            if n:
                labels.add(n)
    return labels


def _has_abnormal(findings: Iterable[dict]) -> bool:
    for f in findings:
        if _to_bool(f.get("abnormal", False)):
            return True
    return False


def map_3class(
    labels: Set[str],
    has_abnormal: bool,
    policy: str,
) -> Optional[int]:
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown mapping policy: {policy}")

    is_chf = any(lb in CHF_LABELS for lb in labels)
    is_pna = any(lb in PNEUMONIA_PROXY_LABELS for lb in labels)
    is_normal = not has_abnormal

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
    # - Normal: no abnormal findings
    # - CHF/Pneumonia: all structured labels must stay inside the target family
    if is_normal:
        return LABEL_TO_INT["Normal"]
    if labels and labels.issubset(CHF_LABELS):
        return LABEL_TO_INT["CHF"]
    if labels and labels.issubset(PNEUMONIA_PROXY_LABELS):
        return LABEL_TO_INT["Pneumonia"]
    return None


def build_grounded_index(grounded_data: list, policy: str) -> Tuple[Dict[str, dict], dict]:
    by_image = {}
    dropped = Counter()
    mapped_counter = Counter()
    label_vocab = Counter()

    for item in grounded_data:
        image_id = str(item.get("ImageID", "")).strip()
        if not image_id:
            dropped["missing_image_id"] += 1
            continue

        findings = item.get("findings", []) or []
        labels = _iter_labels(findings)
        for lb in labels:
            label_vocab[lb] += 1

        abnormal = _has_abnormal(findings)
        mapped = map_3class(labels, abnormal, policy=policy)
        if mapped is None:
            dropped["unmapped_by_policy"] += 1
            continue

        by_image[image_id] = {
            "study_id": str(item.get("StudyID", "")).strip(),
            "image_id": image_id,
            "label": int(mapped),
            "label_name": LABEL_NAMES[int(mapped)],
            "has_abnormal": bool(abnormal),
            "matched_chf": any(lb in CHF_LABELS for lb in labels),
            "matched_pneumonia": any(lb in PNEUMONIA_PROXY_LABELS for lb in labels),
            "labels": sorted(list(labels)),
        }
        mapped_counter[LABEL_NAMES[int(mapped)]] += 1

    stats = {
        "grounded_total": len(grounded_data),
        "grounded_mapped": len(by_image),
        "grounded_dropped": dict(dropped),
        "grounded_label_distribution": dict(mapped_counter),
        "top_structured_labels": dict(label_vocab.most_common(30)),
    }
    return by_image, stats


def build_rows(
    annotation_obj: dict,
    grounded_index: Dict[str, dict],
    images_root: Path,
) -> Tuple[list, dict]:
    rows = []
    dropped = Counter()
    split_counter = Counter()
    split_label_counter = {}
    seen = set()

    for split, items in annotation_obj.items():
        split_label_counter.setdefault(split, Counter())
        for record in items:
            rid = str(record.get("id", "")).strip()
            report = str(record.get("report", "")).strip()
            image_list = record.get("image_path", []) or []
            if not isinstance(image_list, list):
                dropped["bad_image_path_field"] += 1
                continue

            for image_id in image_list:
                image_id = str(image_id).strip()
                if not image_id:
                    dropped["empty_image_id"] += 1
                    continue
                key = (split, image_id)
                if key in seen:
                    dropped["duplicate_split_image"] += 1
                    continue
                seen.add(key)

                g = grounded_index.get(image_id)
                if g is None:
                    dropped["missing_grounded_mapping"] += 1
                    continue

                rel_image_path = Path(images_root.name) / image_id
                abs_image_path = images_root / image_id
                if not abs_image_path.exists():
                    dropped["missing_image_file"] += 1
                    continue

                row = {
                    "split": split,
                    "record_id": rid,
                    "study_id": g["study_id"],
                    "image_id": g["image_id"],
                    "image_path": str(rel_image_path).replace("\\", "/"),
                    "label": g["label"],
                    "label_name": g["label_name"],
                    "has_abnormal": int(g["has_abnormal"]),
                    "matched_chf": int(g["matched_chf"]),
                    "matched_pneumonia": int(g["matched_pneumonia"]),
                    "report": report,
                    "structured_labels": "|".join(g["labels"]),
                }
                rows.append(row)
                split_counter[split] += 1
                split_label_counter[split][g["label_name"]] += 1

    stats = {
        "annotation_total": int(sum(len(v) for v in annotation_obj.values())),
        "mapped_rows": len(rows),
        "dropped": dict(dropped),
        "split_counts": dict(split_counter),
        "split_label_counts": {
            s: dict(c) for s, c in split_label_counter.items()
        },
    }
    return rows, stats


def main():
    args = parse_args()
    pad_root = Path(args.padchest_dir)
    if not pad_root.is_absolute():
        pad_root = PROJECT_ROOT / pad_root
    ann_path = pad_root / args.annotation_file
    grounded_path = pad_root / args.grounded_file
    images_root = pad_root / args.images_subdir

    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation JSON not found: {ann_path}")
    if not grounded_path.exists():
        raise FileNotFoundError(f"Grounded JSON not found: {grounded_path}")
    if not images_root.exists():
        raise FileNotFoundError(f"Image folder not found: {images_root}")

    if args.out_csv.strip():
        out_csv = Path(args.out_csv)
        if not out_csv.is_absolute():
            out_csv = PROJECT_ROOT / out_csv
    else:
        out_csv = pad_root / f"padchest_3class_mapped_{args.mapping_policy}.csv"
    if args.out_summary.strip():
        out_summary = Path(args.out_summary)
        if not out_summary.is_absolute():
            out_summary = PROJECT_ROOT / out_summary
    else:
        out_summary = pad_root / f"padchest_3class_mapped_{args.mapping_policy}_summary.json"

    print(f"[Load] {ann_path}")
    with open(ann_path, "r", encoding="utf-8") as f:
        annotation_obj = json.load(f)
    print(f"[Load] {grounded_path}")
    with open(grounded_path, "r", encoding="utf-8") as f:
        grounded_data = json.load(f)

    grounded_index, grounded_stats = build_grounded_index(
        grounded_data=grounded_data,
        policy=args.mapping_policy,
    )
    rows, row_stats = build_rows(
        annotation_obj=annotation_obj,
        grounded_index=grounded_index,
        images_root=images_root,
    )

    df = pd.DataFrame(rows)
    if not df.empty:
        split_order = {"train": 0, "val": 1, "test": 2}
        df["_split_order"] = df["split"].map(split_order).fillna(999).astype(int)
        df = df.sort_values(by=["_split_order", "split", "image_id"]).drop(
            columns=["_split_order"]
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")

    summary = {
        "mapping_policy": args.mapping_policy,
        "paths": {
            "padchest_dir": str(pad_root),
            "annotation_file": str(ann_path),
            "grounded_file": str(grounded_path),
            "images_root": str(images_root),
            "out_csv": str(out_csv),
            "out_summary": str(out_summary),
        },
        "label_names": LABEL_NAMES,
        "chf_labels": sorted(list(CHF_LABELS)),
        "pneumonia_proxy_labels": sorted(list(PNEUMONIA_PROXY_LABELS)),
        "grounded_stats": grounded_stats,
        "row_stats": row_stats,
    }
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("PadChest 3-class mapping done")
    print("=" * 72)
    print(f"Policy      : {args.mapping_policy}")
    print(f"Rows mapped : {len(df)}")
    print(f"CSV         : {out_csv}")
    print(f"Summary     : {out_summary}")
    if not df.empty:
        all_counts = df["label_name"].value_counts().to_dict()
        print(
            "All labels  : "
            f"CHF={all_counts.get('CHF', 0)}, "
            f"Normal={all_counts.get('Normal', 0)}, "
            f"Pneumonia={all_counts.get('Pneumonia', 0)}"
        )


if __name__ == "__main__":
    main()
