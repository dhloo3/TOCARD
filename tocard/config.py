"""Central configuration for ToCARD experiments.

Paths are resolved relative to the repository root so scripts can be run from
the root directory or from their own subdirectories.
"""

import torch

from tocard.paths import project_path


# Paths
DATA_DIR = str(project_path("mimic_part_jpg"))
CHEXPERT_DIR = str(project_path("CheXpert-v1.0-small"))
OUTPUT_DIR = str(project_path("output", "phase2_student_baseline"))
PRETRAIN_DIR = str(project_path("pretrain"))


# Training
BATCH_SIZE = 32
NUM_WORKERS = 4
N_EPOCHS = 30
INIT_LR = 1e-4
WEIGHT_DECAY = 1e-4
USE_WEIGHTED_SAMPLER = True
USE_WEIGHTED_LOSS = True


# Model
BACKBONE = "densenet121"  # densenet121 | resnet50 | resnet34 | efficientnet_b0
NUM_CLASSES = 3  # CHF, Normal, Pneumonia
FREEZE_BACKBONE = False
USE_PRETRAINED_BACKBONE = True


# Data augmentation
AUG_ROTATION = 5
AUG_CROP_SCALE = (0.8, 1.0)
AUG_HFLIP = True


# Evaluation and checkpointing
EVAL_TRAIN = False
SAVE_BEST_BY = "auc"  # acc | auc | loss


# Visualization
VIZ_NUM_SAMPLES = 16
VIZ_FREQ = 3


# Reproducibility
SEED = 42


# Distillation
DISTILL_TEACHER = "gaze_tri"  # gaze_tri | plain | last

_TEACHER_PATHS = {
    "gaze_tri": str(project_path("output", "phase2_teacher_pretrain", "teacher_gaze_tri", "teacher_gaze_tri_best_model.pth")),
    "plain": str(project_path("output", "phase2_teacher_pretrain", "teacher_best_model.pth")),
    "last": str(project_path("output", "phase2_teacher_pretrain", "teacher_last_best_model.pth")),
}
TEACHER_WEIGHTS = _TEACHER_PATHS[DISTILL_TEACHER]
STUDENT_WEIGHTS = str(project_path("output", "phase2_student_baseline", "best_auc.pth"))
DISTILL_PEAK = 5.0
DISTILL_FINAL = 0.5
DISTILL_WARMUP = 10
DISTILL_TEMP = 2.0
DISTILL_LR = 5e-5
DISTILL_PATIENCE = 10
MIMIC_REPORTS_FILE = str(project_path("mimic_part_jpg", "mimic_cxr_aug_train.csv"))


# Teacher pretraining
TEACHER_OUTPUT_DIR = str(project_path("output", "phase2_teacher_pretrain"))
TEACHER_N_EPOCHS = 30
TEACHER_LR = 5e-5
TEACHER_WD = 1e-4
TEACHER_FREEZE_BACKBONE = False
TEACHER_FREEZE_MODULATOR = False
TEACHER_SAVE_BEST_BY = "auc"  # acc | auc
TEACHER_PATIENCE = 10


# Device
DEVICE = "cuda"
if DEVICE == "cuda" and not torch.cuda.is_available():
    DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[config] GPU unavailable, using {DEVICE}")
elif DEVICE == "cuda":
    print(f"[config] Using GPU: {torch.cuda.get_device_name(0)}")

