from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import Subset
import pandas as pd
import torch
from PIL import Image
import numpy as np
import os
from glob import glob
import random
import ast
from pathlib import Path
from typing import Optional


DEFAULT_3CLASS_LABELS = ["CHF", "Normal", "pneumonia"]
DEFAULT_3CLASS_LABELSDICT = {"CHF": 0, "Normal": 1, "pneumonia": 2}


def read_mimic(batchsize, data_dir='mimic_part_jpg', use_text=False, 
               use_real_reports=False, reports_file=None):
    """
    Args:
        # Implementation note.
        # Implementation note.
        # Implementation note.
        # Implementation note.
        # Implementation note.
    """
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomRotation((-5,5)),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    
    image_datasets = {x: dataset(data_dir=data_dir, mode=x, transform=data_transforms[x], use_text=use_text,
                                 use_real_reports=use_real_reports, reports_file=reports_file)
                      for x in ['train', 'test']}
    
    data_loader_train = DataLoader(dataset=image_datasets['train'],
                                   batch_size=batchsize,
                                   shuffle=True,
                                   pin_memory=True
)
    data_loader_test = DataLoader(dataset=image_datasets['test'],
                                  batch_size=batchsize,
                                  shuffle=False,
                                  pin_memory=True
)
    
    return data_loader_train, data_loader_test

class dataset(Dataset):

    def __init__(self, data_dir='mimic_part_jpg', mode="train", transform=None, use_text=False, 
                 use_real_reports=False, reports_file=None):
        """
        Args:
            # Implementation note.
            # Implementation note.
            # Implementation note.
            # Implementation note.
            # Implementation note.
            # Implementation note.
        """
        self.root = data_dir
        self.mode = mode
        self.T = transform
        self.use_text = use_text
        self.use_real_reports = use_real_reports
        self.reports_file = reports_file
        
        # Implementation note.
        if self.T is None:
            self.T = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
            ])
        # Implementation note.
        # Dataset and label handling.
        self.labels = DEFAULT_3CLASS_LABELS
        self.labelsdict = DEFAULT_3CLASS_LABELSDICT
        self.samples = []  # list of (img_path, label_name, dicom_id)
        for i in range(len(self.labels)):
            for fp in glob(os.path.join(self.root, self.mode, self.labels[i], "*.jpg")):
                dicom_id = os.path.splitext(os.path.basename(fp))[0]
                self.samples.append((fp, self.labels[i], dicom_id))

        # Implementation note.
        self.csv = pd.read_csv(os.path.join(self.root, "gaze", "fixations.csv"))

        # Implementation note.
        self.reports_dict = {}
        self.mimic_csv_rows = {}  # dicom_id → full CSV row 

        if self.use_text and self.use_real_reports and reports_file and os.path.exists(reports_file):
            try:
                reports_df = pd.read_csv(reports_file)
                dicom_col = None
                text_col = None
                for col in reports_df.columns:
                    cl = col.lower()
                    if dicom_col is None and ('dicom' in cl or 'study_id' in cl or 'subject_id' in cl):
                        dicom_col = col
                    if text_col is None and ('findings' in cl or 'impression' in cl or cl == 'text'):
                        text_col = col

                if dicom_col and text_col:
                    for _, row in reports_df.iterrows():
                        raw_text = row[text_col]
                        # Implementation note.
                        report_text = self._extract_first_report(raw_text)
                        if not report_text:
                            continue
                        # Implementation note.
                        raw_ids = row.get('image', '')
                        parsed_ids = self._parse_image_list(raw_ids)
                        for dicom_id in parsed_ids:
                            if dicom_id not in self.reports_dict:
                                self.reports_dict[dicom_id] = report_text
                                self.mimic_csv_rows[dicom_id] = row
                    loaded = len(self.reports_dict)
                    print(f"[MIMICDataset] info {loaded} (info {os.path.basename(reports_file)})")
                    # Implementation note.
                    covered = sum(1 for _, _, did in self.samples if did in self.reports_dict)
                    print(f"[MIMICDataset] Info: {covered}/{len(self.samples)} info ")
                else:
                    print(f"[MIMICDataset] ⚠️ missing DICOM column({dicom_col})({text_col})")
                    print(f"              Info: {list(reports_df.columns)}")
            except Exception as e:
                print(f"[MIMICDataset] ⚠️ Info: {e}, info ")
                self.use_real_reports = False

        # Implementation note.
        self.medical_text_templates = {
            'CHF': [
                "Patient reports shortness of breath and fatigue",
                "History of hypertension and heart disease",
                "Swelling in legs and abdomen noted",
                "Difficulty breathing when lying down",
                "Recent weight gain and fluid retention"
            ],
            'Normal': [
                "Routine health checkup, no complaints",
                "Annual screening examination",
                "No respiratory or cardiac symptoms reported",
                "Asymptomatic patient for preventive care",
                "General wellness check requested"
            ],
            'pneumonia': [
                "Fever, cough with productive sputum",
                "Chest pain when breathing deeply",
                "Recent upper respiratory info ection",
                "Shortness of breath with exertion",
                "Night sweats and chills reported"
            ]
        }
        
        
        
    def __len__(self):
        return len(self.samples)

    def _parse_image_list(self, raw: str) -> list:
        """Implementation note."""
        if not raw or str(raw).strip() in ('', 'nan', '[]'):
            return []
        try:
            items = ast.literal_eval(raw)
            if isinstance(items, list):
                return [os.path.splitext(os.path.basename(p))[0] for p in items]
        except Exception:
            pass
        return []

    def _extract_first_report(self, raw: str) -> str:
        """Implementation note."""
        if not raw or str(raw).strip() in ('', 'nan', '[]'):
            return ''
        try:
            items = ast.literal_eval(raw)
            if isinstance(items, list) and len(items) > 0:
                first = str(items[0]).strip()
                if first and first.lower() not in ('', 'nan', '[]'):
                    return first
        except Exception:
            pass
        return ''

    def _load_gaze(self, dicom_id: str) -> np.ndarray:
        """Implementation note."""
        gaze = np.zeros((224, 224), dtype=np.float32)
        idcsv = self.csv[self.csv["DICOM_ID"] == dicom_id]
        prev_t = 0.0
        for _, row in idcsv.iterrows():
            t = float(row["Time (in secs)"])
            if prev_t == 0.0:
                dt = t
            else:
                dt = t - prev_t
            prev_t = t
            x = int(row["X_ORIGINAL"])
            y = int(row["Y_ORIGINAL"])
            if 0 <= x < 224 and 0 <= y < 224:
                gaze[y, x] += dt
        # Implementation note.
        if gaze.max() - gaze.min() > 1e-6:
            gaze = (gaze - gaze.min()) / (gaze.max() - gaze.min())
        return gaze

    def __getitem__(self, idx):
        imgpath, label_name, dicom_id = self.samples[idx]

        # load image
        with open(imgpath, "rb") as f:
            img = Image.open(f).convert("RGB")

        label = self.labelsdict[label_name]

        # load gaze
        gaze = self._load_gaze(dicom_id)
        gaze = (((np.log(gaze + 0.01) - np.log(0.01)) /
                 (np.log(1.01) - np.log(0.01))) * 255).astype(np.uint8)
        gimg = Image.fromarray(np.stack([gaze] * 3, axis=-1))

        # text
        if self.use_text:
            if self.use_real_reports and dicom_id in self.reports_dict:
                text = self.reports_dict[dicom_id]
            else:
                text = random.choice(self.medical_text_templates[label_name])
        else:
            text = ''

        # transform
        state = torch.get_rng_state()
        img_t = self.T(img)
        img_t = (img_t - torch.tensor([0.485, 0.456, 0.406], device=img_t.device).view(1, 3, 1, 1)) / \
               torch.tensor([0.229, 0.224, 0.225], device=img_t.device).view(1, 3, 1, 1)
        torch.set_rng_state(state)
        gaze_t = self.T(gimg)
        gaze_np = gaze_t[0].cpu().numpy() if isinstance(gaze_t, torch.Tensor) else gaze_t[0]
        gaze_out = self.getPatchGaze(gaze_np)
        gaze_out = torch.from_numpy(gaze_out).float()

        if self.use_text:
            return img_t, label, gaze_out, text
        else:
            return img_t, label, gaze_out

    def getPatchGaze(self, gaze):
        g = np.zeros((56,56), dtype=np.float32)
        for i in range(56):
            for j in range(56):
                x1 = 4*i-7
                x2 = 4*i+7
                y1 = 4*j-7
                y2 = 4*j+7
                if x1 < 0:
                    x1 = 0
                if y1 < 0:
                    y1 = 0
                if x2 > 223:
                    x2 = 223
                if y2 > 223:
                    y2 = 223
                g[i,j] = gaze[x1:x2, y1:y2].sum()
        if g.max()-g.min() != 0:
            g = (g-g.min())/(g.max()-g.min())
        return g


def read_chexpert_3class(
    batchsize,
    data_dir="CheXpert",
    split="valid",
    use_text=False,
    frontal_only=True,
    pin_memory=True,
):
    """
    CheXpert cross-dataset evaluation loader.

    It maps CheXpert multi-label annotations into this repo's 3-class setup:
      - pneumonia: Pneumonia == 1
      - Normal: No Finding == 1
      - CHF: Cardiomegaly == 1 OR Edema == 1

    Samples with no label hit, or multiple hits, are skipped.
    Returns samples as (img, label, gaze_dummy[, text]) for compatibility with existing loops.
    """
    data_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
)
    ds = CheXpert3ClassDataset(
        data_dir=data_dir,
        split=split,
        transform=data_transform,
        use_text=use_text,
        frontal_only=frontal_only,
)
    return DataLoader(
        dataset=ds,
        batch_size=batchsize,
        shuffle=False,
        pin_memory=pin_memory,
)


class CheXpert3ClassDataset(Dataset):
    def __init__(
        self,
        data_dir="CheXpert",
        split="valid",
        transform=None,
        use_text=False,
        frontal_only=True,
):
        self.root = data_dir
        self.split = split
        self.T = transform
        self.use_text = use_text
        self.frontal_only = frontal_only

        if self.T is None:
            self.T = transforms.Compose(
                [transforms.Resize((224, 224)), transforms.ToTensor()]
)

        self.labels = DEFAULT_3CLASS_LABELS
        self.labelsdict = DEFAULT_3CLASS_LABELSDICT

        csv_path = os.path.join(self.root, f"{split}.csv")
        self.df = pd.read_csv(csv_path)

        self.medical_text_templates = {
            "CHF": [
                "Patient reports shortness of breath and fatigue",
                "History of hypertension and heart disease",
                "Swelling in legs and abdomen noted",
                "Difficulty breathing when lying down",
                "Recent weight gain and fluid retention",
            ],
            "Normal": [
                "Routine health checkup, no complaints",
                "Annual screening examination",
                "No respiratory or cardiac symptoms reported",
                "Asymptomatic patient for preventive care",
                "General wellness check requested",
            ],
            "pneumonia": [
                "Fever, cough with productive sputum",
                "Chest pain when breathing deeply",
                "Recent upper respiratory info ection",
                "Shortness of breath with exertion",
                "Night sweats and chills reported",
            ],
        }

        self.rows = []
        for _, row in self.df.iterrows():
            if self.frontal_only:
                if str(row.get("Frontal/Lateral", "")).strip() != "Frontal":
                    continue

            label = self._map_row_to_3class(row)
            if label is None:
                continue

            path_rel = str(row["Path"]).strip()
            img_path = os.path.join(self.root, path_rel)

            # This repo stores images as CheXpert/{train,valid}/..., while the official CSV paths
            # are CheXpert-v1.0-small/{train,valid}/...
            if not os.path.exists(img_path):
                parts = path_rel.replace("\\", "/").split("/")
                # drop the leading "CheXpert-v1.0-small"
                if len(parts) >= 2 and parts[0].startswith("CheXpert"):
                    img_path_alt = os.path.join(self.root, *parts[1:])
                    if os.path.exists(img_path_alt):
                        img_path = img_path_alt
                    else:
                        continue
                else:
                    continue

            self.rows.append((img_path, label))

    def _as_pos(self, v) -> bool:
        try:
            return float(v) == 1.0
        except Exception:
            return False

    def _map_row_to_3class(self, row):
        is_pna = self._as_pos(row.get("Pneumonia", 0.0))
        is_normal = self._as_pos(row.get("No Finding", 0.0))
        is_chf = self._as_pos(row.get("Cardiomegaly", 0.0)) or self._as_pos(
            row.get("Edema", 0.0)
)

        positives = sum([is_pna, is_chf, is_normal])
        if positives != 1:
            return None

        if is_pna:
            return self.labelsdict["pneumonia"]
        if is_chf:
            return self.labelsdict["CHF"]
        return self.labelsdict["Normal"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        imgpath, label = self.rows[idx]
        label_name = self.labels[label]

        with open(imgpath, "rb") as f:
            img = Image.open(f).convert("RGB")

        state = torch.get_rng_state()
        img = self.T(img)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        img = (img - mean) / std
        torch.set_rng_state(state)

        gaze = torch.zeros((56, 56), dtype=torch.float32)

        if self.use_text:
            text = random.choice(self.medical_text_templates[label_name])
            return img, label, gaze, text
        return img, label, gaze


# =============================================================================
# Implementation note.
# =============================================================================

NIH_DISEASE_COLS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]

NIH_TEXT_TEMPLATES = {
    "CHF": [
        "Patient reports shortness of breath and fatigue",
        "History of hypertension and heart disease",
        "Swelling in legs and abdomen noted",
        "Difficulty breathing when lying down",
        "Recent weight gain and fluid retention",
    ],
    "Normal": [
        "Routine health checkup, no complaints",
        "Annual screening examination",
        "No respiratory or cardiac symptoms reported",
        "Asymptomatic patient for preventive care",
        "General wellness check requested",
    ],
    "Pneumonia": [
        "Fever, cough with productive sputum",
        "Chest pain when breathing deeply",
        "Recent upper respiratory info ection",
        "Shortness of breath with exertion",
        "Night sweats and chills reported",
    ],
}


def _build_nih_image_index(data_dir: str) -> dict:
    """
    # Implementation note.

    Args:
        # Implementation note.

    Returns:
        filename_to_path: {"00005822_004.png": "/abs/path/to/00005822_004.png",...}
    """
    root = data_dir
    filename_to_path = {}
    datacrop_dirs = [
        p for p in glob(os.path.join(root, "Datacrop-*"))
        if os.path.isdir(p)
    ]
    for dc_dir in datacrop_dirs:
        image_subdirs = glob(os.path.join(dc_dir, "Datacrop", "images_*"))
        for subdir in image_subdirs:
            for fp in glob(os.path.join(subdir, "*.png")):
                fname = os.path.basename(fp)
                if fname not in filename_to_path:
                    filename_to_path[fname] = fp
    print(f"[NIH] info {len(filename_to_path)} info ")
    return filename_to_path


def _nih_row_to_3class(row, mapping_policy: str = "priority") -> Optional[int]:
    """
    # Implementation note.

    # Implementation note.
      - CHF      = Cardiomegaly==1 OR Edema==1
      - Pneumonia = Pneumonia==1
      - Normal   = info  0

    Returns:
        0 (CHF) / 1 (Normal) / 2 (Pneumonia) / None
    """
    def _as_float(v) -> float:
        try:
            return float(v)
        except Exception:
            return float("nan")

    def _as_pos(v) -> bool:
        return _as_float(v) == 1.0

    def _as_zero(v) -> bool:
        return _as_float(v) == 0.0

    is_cardiomegaly = _as_pos(row.get("Cardiomegaly", 0.0))
    is_edema = _as_pos(row.get("Edema", 0.0))
    is_chf = is_cardiomegaly or is_edema
    is_pneumonia = _as_pos(row.get("Pneumonia", 0.0))

    other_cols = [
        c for c in NIH_DISEASE_COLS
        if c not in {"Cardiomegaly", "Edema", "Pneumonia"}
    ]
    other_cols_all_zero = all(_as_zero(row.get(col, 0.0)) for col in other_cols)

    # Implementation note.
    is_normal = all(_as_zero(row.get(col, 0.0)) for col in NIH_DISEASE_COLS)

    if mapping_policy not in {"priority", "exclusive", "clean_strict"}:
        raise ValueError(f"Unknown mapping_policy: {mapping_policy}")

    if mapping_policy == "clean_strict":
        if is_normal:
            return 1
        if is_chf and _as_zero(row.get("Pneumonia", 0.0)) and other_cols_all_zero:
            return 0
        if (
            is_pneumonia
            and _as_zero(row.get("Cardiomegaly", 0.0))
            and _as_zero(row.get("Edema", 0.0))
            and other_cols_all_zero
):
            return 2
        return None

    if mapping_policy == "exclusive":
        # Implementation note.
        positives = sum([is_chf, is_pneumonia, is_normal])
        if positives != 1:
            return None
        if is_chf:
            return 0
        if is_pneumonia:
            return 2
        return 1  # Normal

    # Dataset and label handling.
    # CHF > Pneumonia > Normal
    if is_chf:
        return 0
    if is_pneumonia:
        return 2
    if is_normal:
        return 1
    return None


class NIH3ClassDataset(Dataset):
    """
    # Implementation note.

    # Implementation note.
      0 → CHF
      1 → Normal
      2 → Pneumonia
    """

    def __init__(
        self,
        data_dir: str = "NIH ChestX-ray14",
        split: str = "train",
        transform=None,
        use_text: bool = False,
        csv_filename: Optional[str] = None,
        mapping_policy: str = "priority",
):
        self.root = data_dir
        self.split = split
        self.T = transform
        self.use_text = use_text
        self.csv_filename = csv_filename
        self.mapping_policy = mapping_policy

        if self.T is None:
            self.T = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

        # Dataset and label handling.
        self.labels = ["CHF", "Normal", "Pneumonia"]
        self.labelsdict = {"CHF": 0, "Normal": 1, "Pneumonia": 2}

        # Implementation note.
        if self.csv_filename is None:
            self.csv_filename = f"{split}.csv"
        csv_path = os.path.join(self.root, self.csv_filename)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"NIH CSV Info: {csv_path}")
        self.df = pd.read_csv(csv_path)
        total_rows = len(self.df)

        # Implementation note.
        self.filename_to_path = _build_nih_image_index(self.root)

        # Implementation note.
        self.rows = []       # list of (img_path, label_int)
        missing_count = 0
        class_counts = {0: 0, 1: 0, 2: 0}

        for _, row in self.df.iterrows():
            label_int = _nih_row_to_3class(row, mapping_policy=self.mapping_policy)
            if label_int is None:
                continue

            fname = str(row.get("Image Index", "")).strip()
            img_path = self.filename_to_path.get(fname, None)

            if img_path is None:
                missing_count += 1
                continue

            self.rows.append((img_path, label_int))
            class_counts[label_int] += 1

        print(
            f"[NIH3ClassDataset] split={split}, csv={self.csv_filename}, "
            f"mapping_policy={self.mapping_policy}, info  CSV info ={total_rows}, "
            f"info ={len(self.rows)}, missing info ={missing_count}"
)
        print(f"  Info: CHF={class_counts[0]}, Normal={class_counts[1]}, Pneumonia={class_counts[2]}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        imgpath, label = self.rows[idx]
        label_name = self.labels[label]

        with open(imgpath, "rb") as f:
            img = Image.open(f).convert("RGB")

        # ImageNet normalize
        state = torch.get_rng_state()
        img_t = self.T(img)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        img_t = (img_t - mean) / std
        torch.set_rng_state(state)

        # dummy gaze
        gaze = torch.zeros((56, 56), dtype=torch.float32)

        if self.use_text:
            text = random.choice(NIH_TEXT_TEMPLATES[label_name])
            return img_t, label, gaze, text
        return img_t, label, gaze


def read_nih_3class(
    batchsize: int,
    data_dir: str = "NIH ChestX-ray14",
    split: str = "train",
    use_text: bool = False,
    pin_memory: bool = True,
    csv_filename: Optional[str] = None,
    mapping_policy: str = "priority",
    num_workers: int = 0,
    max_samples: Optional[int] = None,
):
    """
    NIH ChestX-ray14 info  Loader, info  read_chexpert_3class() info .

    Args:
        # Implementation note.
        # Implementation note.
        # Implementation note.
        # Implementation note.
        # Implementation note.
        # Implementation note.
        mapping_policy: priority | exclusive | clean_strict
        # Implementation note.
        # Implementation note.

    Returns:
        DataLoader, (img, label, gaze) (img, label, gaze, text)
    """
    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    if csv_filename is None:
        if str(split).lower() in {"all", "data", "full"}:
            csv_filename = "Data.csv"
        else:
            csv_filename = f"{split}.csv"

    ds = NIH3ClassDataset(
        data_dir=data_dir,
        split=split,
        transform=data_transform,
        use_text=use_text,
        csv_filename=csv_filename,
        mapping_policy=mapping_policy,
)
    if max_samples is not None and max_samples > 0 and max_samples < len(ds):
        ds = Subset(ds, list(range(max_samples)))
    return DataLoader(
        dataset=ds,
        batch_size=batchsize,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=num_workers,
)


# =============================================================================
# PadChest (subset package) 3-class loader
# =============================================================================

PADCHEST_TEXT_TEMPLATES = {
    "CHF": [
        "Patient reports shortness of breath and fatigue",
        "History of hypertension and heart disease",
        "Swelling in legs and abdomen noted",
        "Difficulty breathing when lying down",
        "Recent weight gain and fluid retention",
    ],
    "Normal": [
        "Routine health checkup, no complaints",
        "Annual screening examination",
        "No respiratory or cardiac symptoms reported",
        "Asymptomatic patient for preventive care",
        "General wellness check requested",
    ],
    "Pneumonia": [
        "Fever, cough with productive sputum",
        "Chest pain when breathing deeply",
        "Recent upper respiratory info ection",
        "Shortness of breath with exertion",
        "Night sweats and chills reported",
    ],
}


class PadChest3ClassDataset(Dataset):
    """
    PadChest_JPG2 3-class Dataset.

    This loader expects a mapped CSV generated by `prepare_padchest_mapped_csvs.py`.
    Required columns:
      - image_path (relative or absolute)
      - label (0/1/2) or label_name (CHF/Normal/Pneumonia)
    Optional:
      - split (train/val/test)
    """

    def __init__(
        self,
        data_dir: str = "PadChest_JPG2",
        split: str = "all",
        transform=None,
        use_text: bool = False,
        csv_filename: str = "padchest_3class_mapped_exclusive.csv",
):
        self.root = data_dir
        self.split = split
        self.T = transform
        self.use_text = use_text
        self.csv_filename = csv_filename
        self.labels = ["CHF", "Normal", "Pneumonia"]
        self.labelsdict = {"CHF": 0, "Normal": 1, "Pneumonia": 2}

        if self.T is None:
            self.T = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

        csv_path = Path(self.csv_filename)
        if not csv_path.is_absolute():
            p1 = Path(self.root) / self.csv_filename
            p2 = Path(self.csv_filename)
            if p1.exists():
                csv_path = p1
            elif p2.exists():
                csv_path = p2
            else:
                raise FileNotFoundError(
                    f"PadChest mapped CSV not found: {p1} or {p2}"
)
        if not csv_path.exists():
            raise FileNotFoundError(f"PadChest mapped CSV not found: {csv_path}")

        self.df = pd.read_csv(csv_path)
        total_rows = len(self.df)

        split_l = str(self.split).strip().lower()
        if split_l not in {"all", "data", "full"}:
            if "split" not in self.df.columns:
                raise ValueError(
                    f"CSV {csv_path} has no 'split' column, cannot filter split={self.split}"
)
            self.df = self.df[
                self.df["split"].astype(str).str.strip().str.lower() == split_l
            ].copy()

        self.rows = []
        class_counts = {0: 0, 1: 0, 2: 0}
        missing_count = 0
        invalid_label_count = 0

        for _, row in self.df.iterrows():
            label = self._parse_label(row)
            if label is None:
                invalid_label_count += 1
                continue

            img_path = self._resolve_image_path(str(row.get("image_path", "")).strip())
            if img_path is None:
                missing_count += 1
                continue

            self.rows.append((img_path, label))
            class_counts[label] += 1

        print(
            f"[PadChest3ClassDataset] split={self.split}, csv={csv_path.name}, "
            f"raw_rows={total_rows}, filtered_rows={len(self.df)}, "
            f"usable={len(self.rows)}, missing_images={missing_count}, "
            f"invalid_label={invalid_label_count}"
)
        print(
            f"  class_counts: CHF={class_counts[0]}, Normal={class_counts[1]}, "
            f"Pneumonia={class_counts[2]}"
)

    def _parse_label(self, row) -> Optional[int]:
        if "label" in row and not pd.isna(row["label"]):
            try:
                v = int(row["label"])
                if v in {0, 1, 2}:
                    return v
            except Exception:
                pass

        name = str(row.get("label_name", "")).strip()
        if name in self.labelsdict:
            return self.labelsdict[name]
        return None

    def _resolve_image_path(self, image_path: str) -> Optional[str]:
        if not image_path:
            return None

        p = Path(image_path)
        candidates = []
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(Path(self.root) / p)
            candidates.append(Path(self.root) / "PadChest_JPG2" / p.name)

        for c in candidates:
            if c.exists():
                return str(c)
        return None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        imgpath, label = self.rows[idx]
        label_name = self.labels[label]

        with open(imgpath, "rb") as f:
            img = Image.open(f).convert("RGB")

        img_t = self.T(img)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_t = (img_t - mean) / std

        gaze = torch.zeros((56, 56), dtype=torch.float32)

        if self.use_text:
            text = random.choice(PADCHEST_TEXT_TEMPLATES[label_name])
            return img_t, label, gaze, text
        return img_t, label, gaze


def read_padchest_3class(
    batchsize: int,
    data_dir: str = "PadChest_JPG2",
    split: str = "all",
    use_text: bool = False,
    pin_memory: bool = True,
    csv_filename: str = "padchest_3class_mapped_exclusive.csv",
    num_workers: int = 0,
    max_samples: Optional[int] = None,
):
    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    ds = PadChest3ClassDataset(
        data_dir=data_dir,
        split=split,
        transform=data_transform,
        use_text=use_text,
        csv_filename=csv_filename,
)
    if max_samples is not None and max_samples > 0 and max_samples < len(ds):
        ds = Subset(ds, list(range(max_samples)))
    return DataLoader(
        dataset=ds,
        batch_size=batchsize,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=num_workers,
)


# =============================================================================
# VinDR-CXR (mapped CSV) 3-class loader
# =============================================================================

VINDR_TEXT_TEMPLATES = {
    "CHF": [
        "Enlarged cardiac silhouette with suspected heart failure pattern",
        "Clinical concern for cardiogenic pulmonary congestion",
        "Cardiomegaly noted on frontal chest radiograph",
    ],
    "Normal": [
        "No acute cardiopulmonary abnormality identified",
        "Normal chest radiograph for routine follow-up",
        "Clear lungs with stable cardiomediastinal silhouette",
    ],
    "Pneumonia": [
        "Patchy air-space opacity consistent with pneumonia",
        "Focal pulmonary consolidation suspicious for info ection",
        "Infiltrative lung opacity suggestive of pneumonia",
    ],
}


class VinDR3ClassDataset(Dataset):
    """
    VinDR-CXR 3-class Dataset from mapped CSV.

    Required columns:
      - image_path (relative or absolute)
      - label (0/1/2) or label_name (CHF/Normal/Pneumonia)
    Optional:
      - split (train/val/test)
    """

    def __init__(
        self,
        data_dir: str = "vinDR-cxr",
        split: str = "all",
        transform=None,
        use_text: bool = False,
        csv_filename: str = "vindr_3class_mapped_exclusive.csv",
):
        self.root = data_dir
        self.split = split
        self.T = transform
        self.use_text = use_text
        self.csv_filename = csv_filename
        self.labels = ["CHF", "Normal", "Pneumonia"]
        self.labelsdict = {"CHF": 0, "Normal": 1, "Pneumonia": 2}

        if self.T is None:
            self.T = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

        csv_path = Path(self.csv_filename)
        if not csv_path.is_absolute():
            p1 = Path(self.root) / self.csv_filename
            p2 = Path(self.csv_filename)
            if p1.exists():
                csv_path = p1
            elif p2.exists():
                csv_path = p2
            else:
                raise FileNotFoundError(
                    f"VinDR mapped CSV not found: {p1} or {p2}"
)
        if not csv_path.exists():
            raise FileNotFoundError(f"VinDR mapped CSV not found: {csv_path}")

        self.df = pd.read_csv(csv_path)
        total_rows = len(self.df)

        split_l = str(self.split).strip().lower()
        if split_l not in {"all", "data", "full"}:
            if "split" not in self.df.columns:
                raise ValueError(
                    f"CSV {csv_path} has no 'split' column, cannot filter split={self.split}"
)
            self.df = self.df[
                self.df["split"].astype(str).str.strip().str.lower() == split_l
            ].copy()

        self.rows = []
        class_counts = {0: 0, 1: 0, 2: 0}
        missing_count = 0
        invalid_label_count = 0

        for _, row in self.df.iterrows():
            label = self._parse_label(row)
            if label is None:
                invalid_label_count += 1
                continue

            row_split = str(row.get("split", "")).strip().lower()
            img_path = self._resolve_image_path(
                str(row.get("image_path", "")).strip(),
                split_name=row_split,
)
            if img_path is None:
                missing_count += 1
                continue

            self.rows.append((img_path, label))
            class_counts[label] += 1

        print(
            f"[VinDR3ClassDataset] split={self.split}, csv={csv_path.name}, "
            f"raw_rows={total_rows}, filtered_rows={len(self.df)}, "
            f"usable={len(self.rows)}, missing_images={missing_count}, "
            f"invalid_label={invalid_label_count}"
)
        print(
            f"  class_counts: CHF={class_counts[0]}, Normal={class_counts[1]}, "
            f"Pneumonia={class_counts[2]}"
)

    def _parse_label(self, row) -> Optional[int]:
        if "label" in row and not pd.isna(row["label"]):
            try:
                v = int(row["label"])
                if v in {0, 1, 2}:
                    return v
            except Exception:
                pass

        name = str(row.get("label_name", "")).strip()
        if name in self.labelsdict:
            return self.labelsdict[name]
        return None

    def _resolve_image_path(self, image_path: str, split_name: str = "") -> Optional[str]:
        if not image_path:
            return None

        p = Path(image_path)
        candidates = []
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(Path(self.root) / p)
            candidates.append(Path(self.root) / "images" / p)
            if split_name:
                candidates.append(Path(self.root) / "images" / split_name / p.name)
            for s in ["train", "val", "test"]:
                candidates.append(Path(self.root) / "images" / s / p.name)

        for c in candidates:
            if c.exists():
                return str(c)
        return None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        imgpath, label = self.rows[idx]
        label_name = self.labels[label]

        with open(imgpath, "rb") as f:
            img = Image.open(f).convert("RGB")

        img_t = self.T(img)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_t = (img_t - mean) / std

        gaze = torch.zeros((56, 56), dtype=torch.float32)

        if self.use_text:
            text = random.choice(VINDR_TEXT_TEMPLATES[label_name])
            return img_t, label, gaze, text
        return img_t, label, gaze


def read_vindr_3class(
    batchsize: int,
    data_dir: str = "vinDR-cxr",
    split: str = "all",
    use_text: bool = False,
    pin_memory: bool = True,
    csv_filename: str = "vindr_3class_mapped_exclusive.csv",
    num_workers: int = 0,
    max_samples: Optional[int] = None,
):
    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    ds = VinDR3ClassDataset(
        data_dir=data_dir,
        split=split,
        transform=data_transform,
        use_text=use_text,
        csv_filename=csv_filename,
)
    if max_samples is not None and max_samples > 0 and max_samples < len(ds):
        ds = Subset(ds, list(range(max_samples)))
    return DataLoader(
        dataset=ds,
        batch_size=batchsize,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=num_workers,
)


# =============================================================================
# Smoke Test
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("NIH3ClassDataset Smoke Test")
    print("=" * 60)

    try:
        nih_loader = read_nih_3class(
            batchsize=8,
            data_dir="NIH ChestX-ray14",
            split="train",
            use_text=True,
)

        dataset_size = len(nih_loader.dataset)
        print(f"\n[INFO] Info: {dataset_size}")

        # Implementation note.
        batch = next(iter(nih_loader))
        if len(batch) == 4:
            img_b, label_b, gaze_b, text_b = batch
        else:
            img_b, label_b, gaze_b = batch
            text_b = None

        print(f"[INFO] img:    {img_b.shape}    (info [B, 3, 224, 224])")
        print(f"[INFO] label:  {label_b.shape}   (info [B])")
        print(f"[INFO] gaze:   {gaze_b.shape}   (info [B, 56, 56])")
        if text_b is not None:
            print(f"[INFO] type={type(text_b)}, len={len(text_b)}")
            print(f"[INFO] Info: {text_b[0][:80]}...")
        else:
            print("[INFO] use_text=False, info ")

        # Implementation note.
        all_labels = []
        for batch in nih_loader:
            all_labels.append(batch[1])
        all_labels = torch.cat(all_labels, dim=0)
        print(f"\n[INFO] Info:")
        for name, idx in {"CHF": 0, "Normal": 1, "Pneumonia": 2}.items():
            count = (all_labels == idx).sum().item()
            print(f"  {name:10s}: {count} ({100*count/len(all_labels):.1f}%)")

        print("\n[INFO] Smoke test info ！")

    except FileNotFoundError as e:
        print(f"\n[INFO] Info: {e}")
    except Exception as e:
        print(f"\n[INFO] Smoke test Info: {e}")
        import traceback
        traceback.print_exc()
