"""
Stage 1: 数据底座与跨域对齐 - 数据质量诊断脚本
=================================================
检查 MIMIC 和 CheXpert 数据的问题：
1. 目录结构是否完整
2. 标签分布
3. Gaze 数据覆盖情况
4. CheXpert -1 值处理
5. 图像-报告-标签对齐情况
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ======================== 配置 ========================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIMIC_DIR = PROJECT_ROOT / "mimic_part_jpg"
CHEXPERT_DIR = PROJECT_ROOT / "CheXpert-v1.0-small"

# 共享标签集合（跨域实验）
SHARED_LABELS = ["CHF", "Normal", "Pneumonia"]
SHARED_LABEL_DICT = {"CHF": 0, "Normal": 1, "Pneumonia": 2}

# ======================== 诊断函数 ========================

def diagnose_mimic():
    """诊断 MIMIC 数据"""
    print("\n" + "="*70)
    print("【诊断1】MIMIC 数据结构")
    print("="*70)
    
    if not MIMIC_DIR.exists():
        print(f"❌ MIMIC 目录不存在: {MIMIC_DIR}")
        return None
    
    # 检查子目录
    expected_dirs = ["train", "test", "gaze"]
    for d in expected_dirs:
        path = MIMIC_DIR / d
        if path.exists():
            print(f"✓ {d}/ 存在")
        else:
            print(f"❌ {d}/ 不存在")
    
    # 检查标签分类目录
    print("\n--- 检查分类目录 ---")
    for split in ["train", "test"]:
        split_dir = MIMIC_DIR / split
        if not split_dir.exists():
            continue
        for label in SHARED_LABELS:
            label_dir = split_dir / label
            if label_dir.exists():
                count = len(list(label_dir.glob("*.jpg")))
                print(f"  {split}/{label}: {count} 张图像")
            else:
                print(f"  ❌ {split}/{label}/ 不存在")
    
    # 检查 Gaze 数据
    print("\n--- 检查 Gaze 数据 ---")
    gaze_dir = MIMIC_DIR / "gaze"
    gaze_fixations_dir = gaze_dir / "fixations"
    
    if gaze_fixations_dir.exists():
        gaze_files = list(gaze_fixations_dir.glob("*.npy"))
        print(f"  ✓ fixations/ 存在，共 {len(gaze_files)} 个 .npy 文件")
    else:
        print(f"  ❌ fixations/ 不存在")
    
    # 检查 fixations.csv
    csv_path = gaze_dir / "fixations.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            print(f"  ✓ fixations.csv 存在，共 {len(df)} 条记录")
            print(f"    列名: {list(df.columns)}")
            print(f"    唯一 DICOM_ID 数量: {df['DICOM_ID'].nunique()}")
        except Exception as e:
            print(f"  ❌ 读取 fixations.csv 失败: {e}")
    else:
        print(f"  ❌ fixations.csv 不存在")
    
    # 统计 Gaze 覆盖率
    if gaze_fixations_dir.exists() and csv_path.exists():
        df = pd.read_csv(csv_path)
        gaze_ids = set([f.stem for f in gaze_fixations_dir.glob("*.npy")])
        csv_ids = set(df['DICOM_ID'].unique())
        
        missing_in_npy = csv_ids - gaze_ids
        missing_in_csv = gaze_ids - csv_ids
        
        print(f"\n  Gaze 覆盖率分析:")
        print(f"    .npy 文件数: {len(gaze_ids)}")
        print(f"    CSV 中唯一 ID 数: {len(csv_ids)}")
        print(f"    仅在 CSV 中存在: {len(missing_in_npy)}")
        print(f"    仅在 .npy 中存在: {len(missing_in_csv)}")
        
        if missing_in_npy:
            print(f"    ⚠️ 警告: {len(missing_in_npy)} 个 ID 在 CSV 中但无 .npy 文件")
            print(f"      示例: {list(missing_in_npy)[:5]}")
    
    return True


def diagnose_mimic_label_distribution():
    """诊断 MIMIC 标签分布"""
    print("\n" + "="*70)
    print("【诊断2】MIMIC 标签分布")
    print("="*70)
    
    if not MIMIC_DIR.exists():
        print("❌ MIMIC 目录不存在")
        return
    
    for split in ["train", "test"]:
        split_dir = MIMIC_DIR / split
        if not split_dir.exists():
            continue
        
        print(f"\n--- {split} 集 ---")
        counts = {}
        for label in SHARED_LABELS:
            label_dir = split_dir / label
            if label_dir.exists():
                count = len(list(label_dir.glob("*.jpg")))
                counts[label] = count
        
        total = sum(counts.values())
        print(f"  总数: {total}")
        for label, count in counts.items():
            pct = count / total * 100 if total > 0 else 0
            print(f"    {label}: {count} ({pct:.1f}%)")
        
        # 检查不平衡
        if counts:
            max_count = max(counts.values())
            min_count = min(counts.values())
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            print(f"  ⚠️ 不平衡比例: {imbalance_ratio:.2f}:1")


def diagnose_chexpert():
    """诊断 CheXpert 数据"""
    print("\n" + "="*70)
    print("【诊断3】CheXpert 数据")
    print("="*70)
    
    if not CHEXPERT_DIR.exists():
        print(f"❌ CheXpert 目录不存在: {CHEXPERT_DIR}")
        return
    
    # 检查 CSV 文件
    for split in ["train", "valid"]:
        csv_path = CHEXPERT_DIR / f"{split}.csv"
        if csv_path.exists():
            print(f"\n--- {split}.csv ---")
            try:
                df = pd.read_csv(csv_path)
                print(f"  总记录数: {len(df)}")
                print(f"  列数: {len(df.columns)}")
                print(f"  列名: {list(df.columns)}")
            except Exception as e:
                print(f"  ❌ 读取失败: {e}")
                continue
            
            # 检查标签列
            target_cols = ["No Finding", "Cardiomegaly", "Edema", "Pneumonia"]
            print(f"\n  目标标签列分析:")
            for col in target_cols:
                if col in df.columns:
                    # 统计各值分布
                    value_counts = df[col].value_counts(dropna=False)
                    print(f"\n    {col}:")
                    for val, cnt in value_counts.items():
                        pct = cnt / len(df) * 100
                        val_str = str(val) if pd.notna(val) else "NaN"
                        print(f"      {val_str}: {cnt} ({pct:.1f}%)")
                else:
                    print(f"    ❌ 列 '{col}' 不存在")
            
            # 分析 -1 值
            print(f"\n  【关键】-1 (Uncertain) 值分析:")
            for col in target_cols:
                if col in df.columns:
                    neg_count = (df[col] == -1).sum()
                    if neg_count > 0:
                        pct = neg_count / len(df) * 100
                        print(f"    {col}: -1 出现 {neg_count} 次 ({pct:.1f}%)")
        else:
            print(f"  ❌ {split}.csv 不存在")
    
    # 检查图像目录
    print(f"\n--- 图像目录检查 ---")
    for split in ["train", "valid"]:
        split_dir = CHEXPERT_DIR / split
        if split_dir.exists():
            patient_count = len(list(split_dir.glob("patient*")))
            print(f"  {split}/: {patient_count} 个患者目录")
        else:
            print(f"  ❌ {split}/ 不存在")


def diagnose_cross_domain_label_mapping():
    """诊断跨域标签映射"""
    print("\n" + "="*70)
    print("【诊断4】跨域标签映射分析")
    print("="*70)
    
    print("\nMIMIC → CheXpert 标签映射:")
    print("-" * 40)
    print("  CHF       → Cardiomegaly=1 或 Edema=1")
    print("  Normal    → No Finding=1")
    print("  Pneumonia → Pneumonia=1")
    
    # 分析 CheXpert 中可映射的样本
    csv_path = CHEXPERT_DIR / "train.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        
        # 筛选 Frontal 图像（更可靠）
        if "Frontal/Lateral" in df.columns:
            df_frontal = df[df["Frontal/Lateral"] == "Frontal"]
            print(f"\n  仅考虑 Frontal 视图: {len(df_frontal)} 条")
        else:
            df_frontal = df
        
        # 应用映射规则
        chf_mask = ((df_frontal["Cardiomegaly"] == 1) | (df_frontal["Edema"] == 1))
        normal_mask = (df_frontal["No Finding"] == 1)
        pneumonia_mask = (df_frontal["Pneumonia"] == 1)
        
        # 排除多标签
        multi_label_mask = chf_mask & (normal_mask | pneumonia_mask)
        multi_label_mask = multi_label_mask | (normal_mask & pneumonia_mask)
        multi_label_mask = multi_label_mask | (pneumonia_mask & chf_mask)
        
        chf_samples = chf_mask.sum() - multi_label_mask.sum()
        normal_samples = normal_mask.sum() - multi_label_mask.sum()
        pneumonia_samples = pneumonia_mask.sum() - multi_label_mask.sum()
        
        print(f"\n  可映射到共享标签的样本数 (去重后):")
        print(f"    CHF:       {chf_samples}")
        print(f"    Normal:    {normal_samples}")
        print(f"    Pneumonia: {pneumonia_samples}")
        print(f"    总计:      {chf_samples + normal_samples + pneumonia_samples}")
        
        # 标签不平衡
        total = chf_samples + normal_samples + pneumonia_samples
        if total > 0 and min(chf_samples, normal_samples, pneumonia_samples) > 0:
            ratio = max(chf_samples, normal_samples, pneumonia_samples) / min(chf_samples, normal_samples, pneumonia_samples)
            print(f"\n  ⚠️ 跨域不平衡比例: {ratio:.2f}:1")


def diagnose_missing_values():
    """诊断缺失值"""
    print("\n" + "="*70)
    print("【诊断5】缺失值和 -1 处理策略建议")
    print("="*70)
    
    csv_path = CHEXPERT_DIR / "train.csv"
    if not csv_path.exists():
        return
    
    df = pd.read_csv(csv_path)
    
    # 筛选 Frontal
    if "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"]
    
    # CheXpert 常用策略
    strategies = {
        "U-Ones": "将 -1 视为正类 (1)",
        "U-Zeroes": "将 -1 视为负类 (0)",
        "U-Ignore": "丢弃含 -1 的样本",
        "LSR": "Label Smoothing Regularization: -1 → 0.5"
    }
    
    print("\nCheXpert -1 (不确定性) 值的处理策略:")
    for name, desc in strategies.items():
        print(f"\n  {name}:")
        print(f"    {desc}")
        
        # 模拟效果
        if name == "U-Ones":
            # 估算正类增加量
            cols = ["Cardiomegaly", "Edema", "Pneumonia"]
            for col in cols:
                if col in df.columns:
                    pos_orig = (df[col] == 1).sum()
                    pos_with_neg = ((df[col] == 1) | (df[col] == -1)).sum()
                    if pos_orig > 0:
                        increase = (pos_with_neg - pos_orig) / pos_orig * 100
                        print(f"      {col}: 正类从 {pos_orig} → {pos_with_neg} (+{increase:.1f}%)")
    
    print("\n" + "="*70)
    print("【建议】统一标签处理策略")
    print("="*70)
    print("""
  对于 MIMIC-CheXpert 跨域实验，建议:
  
  1. 选择 U-Ones 策略（保守但充分利用数据）
     - 符合医学直觉: 放射科医生不确定时通常更谨慎
     - 增加正类样本量，有利于罕见病检测
  
  2. 统一处理流程:
     a) 筛选 Frontal 视图
     b) 对 -1 应用 U-Ones (转为 1)
     c) 合并 Cardiomegaly | Edema → CHF
     d) No Finding=1 → Normal
     e) Pneumonia=1 → Pneumonia
     f) 去重（多标签样本归入首个匹配的类或单独处理）
  
  3. 标签优先级（如果样本同时满足多个类）:
     CHF > Pneumonia > Normal
  """)


def diagnose_image_text_gaze_alignment():
    """诊断图像-报告-Gaze 对齐情况"""
    print("\n" + "="*70)
    print("【诊断6】MIMIC 图像-报告-Gaze 对齐")
    print("="*70)
    
    # 检查 fixations.csv 中的 ID
    gaze_csv = MIMIC_DIR / "gaze" / "fixations.csv"
    if not gaze_csv.exists():
        print("❌ fixations.csv 不存在")
        return
    
    df = pd.read_csv(gaze_csv)
    gaze_ids = set(df['DICOM_ID'].unique())
    
    # 收集所有图像 ID
    image_ids = set()
    for split in ["train", "test"]:
        split_dir = MIMIC_DIR / split
        if not split_dir.exists():
            continue
        for label in SHARED_LABELS:
            label_dir = split_dir / label
            if label_dir.exists():
                for img_path in label_dir.glob("*.jpg"):
                    img_id = img_path.stem  # 文件名不含扩展名
                    image_ids.add(img_id)
    
    # 对齐分析
    print(f"\n  图像文件总数: {len(image_ids)}")
    print(f"  Gaze CSV 中 ID 数: {len(gaze_ids)}")
    print(f"  Gaze .npy 文件数: {len(list((MIMIC_DIR / 'gaze' / 'fixations').glob('*.npy')))}")
    
    # 交集
    aligned = image_ids & gaze_ids
    missing_gaze = image_ids - gaze_ids
    missing_image = gaze_ids - image_ids
    
    print(f"\n  对齐情况:")
    print(f"    ✓ 图像+Gaze对齐: {len(aligned)}")
    print(f"    ⚠️ 有图像无Gaze:  {len(missing_gaze)}")
    print(f"    ⚠️ 有Gaze无图像:  {len(missing_image)}")
    
    if missing_gaze:
        print(f"\n  【问题】{len(missing_gaze)} 张图像没有对应的 Gaze 数据")
        sample_missing = list(missing_gaze)[:5]
        print(f"    示例: {sample_missing}")
        print(f"    建议: 1) 过滤掉这些样本，或 2) 用零热图填充")
    
    return {
        "total_images": len(image_ids),
        "aligned": len(aligned),
        "missing_gaze": len(missing_gaze),
        "missing_gaze_list": list(missing_gaze)[:10]
    }


def generate_summary_report():
    """生成汇总报告"""
    print("\n" + "="*70)
    print("【诊断汇总】")
    print("="*70)
    
    report = """
    数据诊断完成！请关注以下关键问题:
    
    1. MIMIC Gaze 覆盖率
       - 检查有多少图像有对应的 .npy 热图文件
       - 对于缺失样本，需决定是过滤还是用零热图填充
    
    2. CheXpert -1 值处理
       - 建议采用 U-Ones 策略
       - 需在代码中统一处理
    
    3. 跨域标签不平衡
       - CheXpert 中各类样本数量差异较大
       - 建议使用加权采样或损失加权
    
    4. 下一步行动
       - [ ] 确认最终采用哪个 -1 处理策略
       - [ ] 构建统一的标签处理代码
       - [ ] 处理 Gaze 缺失问题
       - [ ] 创建跨域数据集加载器
    """
    print(report)


# ======================== 主程序 ========================
if __name__ == "__main__":
    print("="*70)
    print("  MIMIC-CheXpert 数据质量诊断")
    print("  Stage 1: 数据底座与跨域对齐")
    print("="*70)
    
    diagnose_mimic()
    diagnose_mimic_label_distribution()
    diagnose_chexpert()
    diagnose_cross_domain_label_mapping()
    diagnose_missing_values()
    alignment_result = diagnose_image_text_gaze_alignment()
    
    generate_summary_report()
    
    print("\n✅ 诊断完成！")
