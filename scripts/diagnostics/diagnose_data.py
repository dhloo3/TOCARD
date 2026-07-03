"""
Diagnose dataset integrity for the MIMIC-CXR and CheXpert data roots.

The checks cover directory structure, label distributions, gaze coverage,
CheXpert uncertainty values, and image/report/label alignment.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Implementation note.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIMIC_DIR = PROJECT_ROOT / "mimic_part_jpg"
CHEXPERT_DIR = PROJECT_ROOT / "CheXpert-v1.0-small"

# Implementation note.
SHARED_LABELS = ["CHF", "Normal", "Pneumonia"]
SHARED_LABEL_DICT = {"CHF": 0, "Normal": 1, "Pneumonia": 2}

# Implementation note.

def diagnose_mimic():
    """Prepare dataset-related information."""
    print("\n" + "="*70)
    print("[CHECK 1] MIMIC directory structure")
    print("="*70)
    
    if not MIMIC_DIR.exists():
        print(f"❌ MIMIC data: {MIMIC_DIR}")
        return None
    
    # Implementation note.
    expected_dirs = ["train", "test", "gaze"]
    for d in expected_dirs:
        path = MIMIC_DIR / d
        if path.exists():
            print(f"✓ {d}/ info ")
        else:
            print(f"❌ {d}/ info ")
    
    # Implementation note.
    print("\n--- info  ---")
    for split in ["train", "test"]:
        split_dir = MIMIC_DIR / split
        if not split_dir.exists():
            continue
        for label in SHARED_LABELS:
            label_dir = split_dir / label
            if label_dir.exists():
                count = len(list(label_dir.glob("*.jpg")))
                print(f"  {split}/{label}: {count} info ")
            else:
                print(f"  ❌ {split}/{label}/ info ")
    
    # Implementation note.
    print("\n--- missing gaze info  ---")
    gaze_dir = MIMIC_DIR / "gaze"
    gaze_fixations_dir = gaze_dir / "fixations"
    
    if gaze_fixations_dir.exists():
        gaze_files = list(gaze_fixations_dir.glob("*.npy"))
        print(f"  ✓ fixations/ info {len(gaze_files)} .npy files")
    else:
        print(f"  ❌ fixations/ info ")
    
    # Implementation note.
    csv_path = gaze_dir / "fixations.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            print(f"  ✓ fixations.csv info {len(df)} info ")
            print(f"    Info: {list(df.columns)}")
            print(f"    info  DICOM_ID Info: {df['DICOM_ID'].nunique()}")
        except Exception as e:
            print(f"  ❌ info  fixations.csv Info: {e}")
    else:
        print(f"  ❌ fixations.csv info ")
    
    # Implementation note.
    if gaze_fixations_dir.exists() and csv_path.exists():
        df = pd.read_csv(csv_path)
        gaze_ids = set([f.stem for f in gaze_fixations_dir.glob("*.npy")])
        csv_ids = set(df['DICOM_ID'].unique())
        
        missing_in_npy = csv_ids - gaze_ids
        missing_in_csv = gaze_ids - csv_ids
        
        print(f"\n  gaze data:")
        print(f".npy Info: {len(gaze_ids)}")
        print(f"    CSV info  ID Info: {len(csv_ids)}")
        print(f"    info  CSV Info: {len(missing_in_npy)}")
        print(f"    .npy files: {len(missing_in_csv)}")
        
        if missing_in_npy:
            print(f"    ⚠️ Info: {len(missing_in_npy)} info  ID info  CSV .npy files")
            print(f"      Info: {list(missing_in_npy)[:5]}")
    
    return True


def diagnose_mimic_label_distribution():
    """Prepare dataset-related information."""
    print("\n" + "="*70)
    print("[CHECK 2] MIMIC label distribution")
    print("="*70)
    
    if not MIMIC_DIR.exists():
        print("❌ MIMIC data")
        return
    
    for split in ["train", "test"]:
        split_dir = MIMIC_DIR / split
        if not split_dir.exists():
            continue
        
        print(f"\n--- {split} info  ---")
        counts = {}
        for label in SHARED_LABELS:
            label_dir = split_dir / label
            if label_dir.exists():
                count = len(list(label_dir.glob("*.jpg")))
                counts[label] = count
        
        total = sum(counts.values())
        print(f"  Info: {total}")
        for label, count in counts.items():
            pct = count / total * 100 if total > 0 else 0
            print(f"    {label}: {count} ({pct:.1f}%)")
        
        # Implementation note.
        if counts:
            max_count = max(counts.values())
            min_count = min(counts.values())
            imbalance_ratio = max_count / min_count if min_count > 0 else float('info ')
            print(f"  ⚠️ Info: {imbalance_ratio:.2f}:1")


def diagnose_chexpert():
    """Prepare dataset-related information."""
    print("\n" + "="*70)
    print("[CHECK 3] CheXpert data structure")
    print("="*70)
    
    if not CHEXPERT_DIR.exists():
        print(f"❌ CheXpert data: {CHEXPERT_DIR}")
        return
    
    # Implementation note.
    for split in ["train", "valid"]:
        csv_path = CHEXPERT_DIR / f"{split}.csv"
        if csv_path.exists():
            print(f"\n--- {split}.csv ---")
            try:
                df = pd.read_csv(csv_path)
                print(f"  Info: {len(df)}")
                print(f"  Info: {len(df.columns)}")
                print(f"  Info: {list(df.columns)}")
            except Exception as e:
                print(f"  ❌ Info: {e}")
                continue
            
            # Implementation note.
            target_cols = ["No Finding", "Cardiomegaly", "Edema", "Pneumonia"]
            print(f"\n  Info:")
            for col in target_cols:
                if col in df.columns:
                    # Implementation note.
                    value_counts = df[col].value_counts(dropna=False)
                    print(f"\n    {col}:")
                    for val, cnt in value_counts.items():
                        pct = cnt / len(df) * 100
                        val_str = str(val) if pd.notna(val) else "NaN"
                        print(f"      {val_str}: {cnt} ({pct:.1f}%)")
                else:
                    print(f"    ? Missing column: {col}")
            
            # Implementation note.
            print(f"\n  [INFO] -1 (Uncertain) values:")
            for col in target_cols:
                if col in df.columns:
                    neg_count = (df[col] == -1).sum()
                    if neg_count > 0:
                        pct = neg_count / len(df) * 100
                        print(f"    {col}: -1 info {neg_count} ({pct:.1f}%)")
        else:
            print(f"  ❌ {split}.csv info ")
    
    # Implementation note.
    print(f"\n--- info  ---")
    for split in ["train", "valid"]:
        split_dir = CHEXPERT_DIR / split
        if split_dir.exists():
            patient_count = len(list(split_dir.glob("patient*")))
            print(f"  {split}/: {patient_count} info ")
        else:
            print(f"  ❌ {split}/ info ")


def diagnose_cross_domain_label_mapping():
    """Implementation note"""
    print("\n" + "="*70)
    print("[CHECK 4] Cross-domain label mapping")
    print("="*70)
    
    print("\nMIMIC → CheXpert data:")
    print("-" * 40)
    print("  CHF       → Cardiomegaly=1 info  Edema=1")
    print("  Normal    → No Finding=1")
    print("  Pneumonia → Pneumonia=1")
    
    # Dataset and label handling.
    csv_path = CHEXPERT_DIR / "train.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        
        # Implementation note.
        if "Frontal/Lateral" in df.columns:
            df_frontal = df[df["Frontal/Lateral"] == "Frontal"]
            print(f"\n  info  Frontal Info: {len(df_frontal)} info ")
        else:
            df_frontal = df
        
        # Implementation note.
        chf_mask = ((df_frontal["Cardiomegaly"] == 1) | (df_frontal["Edema"] == 1))
        normal_mask = (df_frontal["No Finding"] == 1)
        pneumonia_mask = (df_frontal["Pneumonia"] == 1)
        
        # Implementation note.
        multi_label_mask = chf_mask & (normal_mask | pneumonia_mask)
        multi_label_mask = multi_label_mask | (normal_mask & pneumonia_mask)
        multi_label_mask = multi_label_mask | (pneumonia_mask & chf_mask)
        
        chf_samples = chf_mask.sum() - multi_label_mask.sum()
        normal_samples = normal_mask.sum() - multi_label_mask.sum()
        pneumonia_samples = pneumonia_mask.sum() - multi_label_mask.sum()
        
        print(f"\n  :")
        print(f"    CHF:       {chf_samples}")
        print(f"    Normal:    {normal_samples}")
        print(f"    Pneumonia: {pneumonia_samples}")
        print(f"    Info:      {chf_samples + normal_samples + pneumonia_samples}")
        
        # Implementation note.
        total = chf_samples + normal_samples + pneumonia_samples
        if total > 0 and min(chf_samples, normal_samples, pneumonia_samples) > 0:
            ratio = max(chf_samples, normal_samples, pneumonia_samples) / min(chf_samples, normal_samples, pneumonia_samples)
            print(f"\n  ⚠️ Info: {ratio:.2f}:1")


def diagnose_missing_values():
    """Implementation note"""
    print("\n" + "="*70)
    print("[CHECK 5] Missing values and -1 policy")
    print("="*70)
    
    csv_path = CHEXPERT_DIR / "train.csv"
    if not csv_path.exists():
        return
    
    df = pd.read_csv(csv_path)
    
    # Implementation note.
    if "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"]
    
    # Dataset and label handling.
    strategies = {
        "U-Ones": "info  -1 (1)",
        "U-Zeroes": "info  -1 (0)",
        # Implementation note.
        "LSR": "Label Smoothing Regularization: -1 → 0.5"
    }
    
    print("\nCheXpert -1  Info:")
    for name, desc in strategies.items():
        print(f"\n  {name}:")
        print(f"    {desc}")
        
        # Implementation note.
        if name == "U-Ones":
            # Implementation note.
            cols = ["Cardiomegaly", "Edema", "Pneumonia"]
            for col in cols:
                if col in df.columns:
                    pos_orig = (df[col] == 1).sum()
                    pos_with_neg = ((df[col] == 1) | (df[col] == -1)).sum()
                    if pos_orig > 0:
                        increase = (pos_with_neg - pos_orig) / pos_orig * 100
                        print(f"      {col}: positives {pos_orig} -> {pos_with_neg} (+{increase:.1f}%)")
    
    print("\n" + "="*70)
    print("[INFO] Suggested fixes")
    print("="*70)
    print("""
  # Implementation note.
  
  # Implementation note.
     # Implementation note.
     # Implementation note.
  
  # Implementation note.
     a) info  Frontal info 
     b) info  -1 info  U-Ones(info  1)
     c) info  Cardiomegaly| Edema → CHF
     d) No Finding=1 → Normal
     e) Pneumonia=1 → Pneumonia
     f) 
  
  # Implementation note.
     CHF > Pneumonia > Normal
  """)


def diagnose_image_text_gaze_alignment():
    """Implementation note."""
    print("\n" + "="*70)
    print("[CHECK 6] MIMIC image-text-gaze alignment")
    print("="*70)
    
    # Implementation note.
    gaze_csv = MIMIC_DIR / "gaze" / "fixations.csv"
    if not gaze_csv.exists():
        print("❌ fixations.csv info ")
        return
    
    df = pd.read_csv(gaze_csv)
    gaze_ids = set(df['DICOM_ID'].unique())
    
    # Implementation note.
    image_ids = set()
    for split in ["train", "test"]:
        split_dir = MIMIC_DIR / split
        if not split_dir.exists():
            continue
        for label in SHARED_LABELS:
            label_dir = split_dir / label
            if label_dir.exists():
                for img_path in label_dir.glob("*.jpg"):
                    img_id = img_path.stem  # info 
                    image_ids.add(img_id)
    
    # Implementation note.
    print(f"\n  Info: {len(image_ids)}")
    print(f"  Gaze CSV info  ID Info: {len(gaze_ids)}")
    print(f"  Gaze.npy Info: {len(list((MIMIC_DIR / 'gaze' / 'fixations').glob('*.npy')))}")
    
    # Implementation note.
    aligned = image_ids & gaze_ids
    missing_gaze = image_ids - gaze_ids
    missing_image = gaze_ids - image_ids
    
    print(f"\n  Info:")
    print(f"    ✓ info +Gaze : {len(aligned)}")
    print(f"    ⚠️ info Gaze:  {len(missing_gaze)}")
    print(f"    ⚠️ info Gaze :  {len(missing_image)}")
    
    if missing_gaze:
        print(f"\n  [INFO] {len(missing_gaze)} samples are missing gaze data")
        sample_missing = list(missing_gaze)[:5]
        print(f"    Info: {sample_missing}")
        print(f"    Info: 1) info  2) info ")
    
    return {
        "total_images": len(image_ids),
        "aligned": len(aligned),
        "missing_gaze": len(missing_gaze),
        "missing_gaze_list": list(missing_gaze)[:10]
    }


def generate_summary_report():
    """Implementation note"""
    print("\n" + "="*70)
    print("[SUMMARY]")
    print("="*70)
    
    report = """
    # Implementation note.
    
    # Implementation note.
       # Implementation note.
       # Implementation note.
    
    # Implementation note.
       # Implementation note.
       # Implementation note.
    
    # Implementation note.
       # Implementation note.
       # Implementation note.
    
    # Implementation note.
       - [ ] info  -1 info 
       - [ ] info 
       - [ ] missing gaze info 
       - [ ] info 
    """
    print(report)


# Implementation note.
if __name__ == "__main__":
    print("="*70)
    print("  MIMIC-CheXpert data")
    print("  Stage 1: info ")
    print("="*70)
    
    diagnose_mimic()
    diagnose_mimic_label_distribution()
    diagnose_chexpert()
    diagnose_cross_domain_label_mapping()
    diagnose_missing_values()
    alignment_result = diagnose_image_text_gaze_alignment()
    
    generate_summary_report()
    
    print("\n✅ info ！")
