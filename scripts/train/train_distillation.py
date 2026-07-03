"""
Train the image-only student with teacher-guided attention distillation.

The frozen tri-modal teacher provides attention targets, while the student is
optimized with classification and attention-distillation losses.
"""

import os
import sys
import time
import random
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Implementation note.
from tocard.config import (
    DATA_DIR, OUTPUT_DIR, BATCH_SIZE, NUM_WORKERS, N_EPOCHS,
    INIT_LR, WEIGHT_DECAY, USE_WEIGHTED_LOSS,
    BACKBONE, NUM_CLASSES, FREEZE_BACKBONE, USE_PRETRAINED_BACKBONE,
    AUG_ROTATION, AUG_CROP_SCALE, AUG_HFLIP,
    EVAL_TRAIN, SAVE_BEST_BY,
    VIZ_NUM_SAMPLES, VIZ_FREQ,
    SEED, DEVICE,
    TEACHER_WEIGHTS, STUDENT_WEIGHTS, DISTILL_PEAK, DISTILL_FINAL, DISTILL_WARMUP, DISTILL_TEMP, DISTILL_PATIENCE, DISTILL_LR, MIMIC_REPORTS_FILE, DISTILL_TEACHER,
)
from tocard.data.data_prep import build_mimic_loaders, compute_class_weights_for_loss
from tocard.models.student_model import StudentModel
from tocard.models.teacher_model import TeacherModel
from tocard.losses.attention_distillation_loss import DistillationLoss

# Implementation note.
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# Implementation note.
_eff_dev = DEVICE
if _eff_dev == "cuda" and not torch.cuda.is_available():
    _eff_dev = "mps" if torch.backends.mps.is_available() else "cpu"
device = torch.device(_eff_dev)
print(f"[INFO] Info: {device}" +
      (f" ({torch.cuda.get_device_name(0)})" if _eff_dev == "cuda" else ""))

# Implementation note.
# Model setup.
# Implementation note.
TEACHER_BACKBONE = BACKBONE   # Teacher backbone(Student)
STUDENT_BACKBONE  = BACKBONE  # Student backbone(Phase 2 info)

# Implementation note.
# Model setup.
teacher_tag = f"teacher_{DISTILL_TEACHER}"
student_tag = "scratch" if not USE_PRETRAINED_BACKBONE else "pretrained"
save_dir = Path(OUTPUT_DIR).parent / "phase3_distillation" / teacher_tag / student_tag
save_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] Teacher: {DISTILL_TEACHER} | StudentInfo: {USE_PRETRAINED_BACKBONE}")
print(f"[INFO] Info: {save_dir}")

writer = SummaryWriter(save_dir)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(save_dir / "train_distillation.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# Implementation note.
log.info("Loading MIMIC data(use_text=True Teacher)...")
try:
    mimic_train_loader, mimic_test_loader = build_mimic_loaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        use_text=True,   # Teacher
        reports_file=MIMIC_REPORTS_FILE,
)
    log.info(f"  train batches: {len(mimic_train_loader)},  test batches: {len(mimic_test_loader)}")
except FileNotFoundError as e:
    log.error(f"Info: {e}")
    sys.exit(1)

mimic_labels = mimic_train_loader.dataset.labels

# Implementation note.
if USE_WEIGHTED_LOSS:
    cls_weights = compute_class_weights_for_loss(mimic_labels, mode="inverse_freq")
    cls_weights = cls_weights.to(device)
    log.info(f"Info: {cls_weights.cpu().tolist()}")
else:
    cls_weights = None

# Model setup.
log.info(f"Teacher: backbone={TEACHER_BACKBONE}, num_classes={NUM_CLASSES}")
teacher = TeacherModel(
    backbone=TEACHER_BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=True,
    freeze_backbone=True,
    freeze_modulator=True,  # Teacher, info 
    gaze_size=56,
).to(device)

if TEACHER_WEIGHTS and os.path.exists(TEACHER_WEIGHTS):
    state = torch.load(TEACHER_WEIGHTS, map_location=device, weights_only=True)
    teacher.load_state_dict(state, strict=False)
    log.info(f"  info {TEACHER_WEIGHTS} Teacher")
else:
    log.warning(f"  Teacher({TEACHER_WEIGHTS}), Teacher(Teacher)")

teacher.freeze_all()   # info 
teacher.eval()

t_info  = teacher.describe()
log.info(f"  Teacher: {t_info ['total_params']:,}  Info: {t_info ['trainable_params']:,}")

# Model setup.
# Training loop handling.
# Implementation note.
# Implementation note.
log.info(f"Student: backbone={STUDENT_BACKBONE}, pretrained={USE_PRETRAINED_BACKBONE}, num_classes={NUM_CLASSES}")
student = StudentModel(
    backbone=STUDENT_BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=USE_PRETRAINED_BACKBONE,
    freeze_backbone=FREEZE_BACKBONE,
).to(device)

s_info  = student.describe()
log.info(f"  Student: {s_info ['total_params']:,}  Info: {s_info ['trainable_params']:,}")

# Model setup.
if STUDENT_WEIGHTS and os.path.exists(STUDENT_WEIGHTS):
    stu_state = torch.load(STUDENT_WEIGHTS, map_location=device, weights_only=True)
    student.load_state_dict(stu_state, strict=False)
    log.info(f"  [*] Student: {STUDENT_WEIGHTS}")
else:
    log.info(f"  [~] info  backbone={'ImageNet ' if USE_PRETRAINED_BACKBONE else 'info '}")

# Implementation note.
criterion = DistillationLoss(
    task_weight=1.0,
    distill_weight=DISTILL_PEAK,
    temperature=DISTILL_TEMP,
    class_weights=cls_weights,
    distill_weight_peak=DISTILL_PEAK,
    distill_weight_final=DISTILL_FINAL,
    distill_warmup_epochs=DISTILL_WARMUP,
    total_epochs=N_EPOCHS,
)
criterion = criterion.to(device)
log.info(f"Info: task_weight=1.0, λ=cosine(0→{DISTILL_PEAK}→{DISTILL_FINAL}, warmup={DISTILL_WARMUP}ep), temperature={DISTILL_TEMP}")

# Model setup.
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, student.parameters()),
    lr=DISTILL_LR,
    weight_decay=WEIGHT_DECAY,
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)
log.info(f"Student: AdamW(lr={DISTILL_LR}, wd={WEIGHT_DECAY}), scheduler: CosineAnnealing(T_max={N_EPOCHS})")

# Implementation note.
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    teacher = nn.DataParallel(teacher)
    student = nn.DataParallel(student)
    log.info(f"  Using DataParallel, info {torch.cuda.device_count()} GPU")

# Implementation note.
def compute_metrics(gt_labels, pd_probs):
    """Compute classification metrics."""
    gt_labels = np.array(gt_labels)
    pd_probs = np.array(pd_probs)
    n_classes = pd_probs.shape[1]
    gt_bin = label_binarize(gt_labels, classes=list(range(n_classes)))
    roc_auc = {}
    for i in range(n_classes):
        if gt_bin[:, i].sum() == 0:
            roc_auc[i] = float("nan")
        else:
            fpr, tpr, _ = roc_curve(gt_bin[:, i], pd_probs[:, i])
            roc_auc[i] = auc(fpr, tpr)
    auc_list = [roc_auc[i] for i in range(n_classes)]
    auc_macro = np.nanmean(auc_list)
    pred = pd_probs.argmax(axis=1)
    acc = (pred == gt_labels).mean()
    return acc, auc_macro, auc_list


# Model setup.
def train_one_epoch(loader, teacher, student, criterion, optimizer, device, epoch):
    teacher.eval()
    student.train()
    total_loss, total_loss_task, total_loss_dist = 0.0, 0.0, 0.0
    total_correct, total_count = 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for batch_idx, (imgs, labels, gaze, texts) in enumerate(pbar):
        imgs = imgs.to(device)
        labels = labels.to(device)
        gaze = gaze.to(device)
        texts = list(texts)   # texts info  list[str](DataLoader info)

        # Model setup.
        with torch.no_grad():
            _, attn_teacher = teacher(imgs, texts, gaze, return_attn=True)   # [B, 1, 7, 7]

        # Model setup.
        logits_student, attn_student = student(imgs, return_attn=True)   # [B, 3], [B, 1, 7, 7]

        # Implementation note.
        loss_dict = criterion(logits_student, labels, attn_student, attn_teacher)
        loss = loss_dict["total"]

        optimizer.zero_grad()
        loss.backward()
        # Implementation note.
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()

        pred = logits_student.argmax(dim=1)
        total_correct += (pred == labels).sum().item()
        total_count += labels.size(0)
        total_loss      += loss_dict["total"].item() * labels.size(0)
        total_loss_task += loss_dict["task"].item() * labels.size(0)
        total_loss_dist += loss_dict["distill"].item() * labels.size(0)

        pbar.set_postfix(
            loss=loss.item(),
            task=loss_dict["task"].item(),
            dist=loss_dict["distill"].item(),
)

    return {
        "loss": total_loss / total_count,
        "task": total_loss_task / total_count,
        "distill": total_loss_dist / total_count,
        "acc": total_correct / total_count,
    }


# Model setup.
@torch.no_grad()
def validate(loader, teacher, student, criterion, device, phase="Val"):
    teacher.eval()
    student.eval()
    all_labels, all_probs = [], []
    total_loss, total_loss_task, total_loss_dist = 0.0, 0.0, 0.0
    total_correct, total_count = 0, 0

    pbar = tqdm(loader, desc=f"{phase}", leave=False)
    for imgs, labels, gaze, texts in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        gaze = gaze.to(device)
        texts = list(texts)

        with torch.no_grad():
            _, attn_teacher = teacher(imgs, texts, gaze, return_attn=True)
            logits_student, attn_student = student(imgs, return_attn=True)

        loss_dict = criterion(logits_student, labels, attn_student, attn_teacher)
        probs = torch.softmax(logits_student, dim=1)

        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        total_correct += (logits_student.argmax(1) == labels).sum().item()
        total_count += labels.size(0)
        total_loss      += loss_dict["total"].item() * labels.size(0)
        total_loss_task += loss_dict["task"].item() * labels.size(0)
        total_loss_dist += loss_dict["distill"].item() * labels.size(0)
        pbar.set_postfix(loss=total_loss / total_count, acc=total_correct / total_count)

    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    acc, auc_macro, auc_list = compute_metrics(all_labels, all_probs)

    return {
        "loss": total_loss / total_count,
        "task": total_loss_task / total_count,
        "distill": total_loss_dist / total_count,
        "acc": acc,
        "auc": auc_macro,
        "auc_per_class": auc_list,
    }


# Model setup.
def save_attention_comparison(teacher, student, loader, device, epoch, save_dir, num_samples=8):
    """
    Info: Teacher attention (A_T) vs Student attention (A_S) info .
    # Implementation note.
    """
    import matplotlib.pyplot as plt

    teacher.eval()
    student.eval()

    imgs, labels, gaze, texts = next(iter(loader))
    imgs = imgs.to(device)
    gaze_viz = gaze.to(device)
    texts = list(texts)
    n = min(num_samples, imgs.size(0))

    with torch.no_grad():
        _, attn_teacher = teacher(imgs[:n], texts[:n], gaze_viz[:n], return_attn=True)
        _, attn_student = student(imgs[:n], return_attn=True)

    attn_t = attn_teacher.detach().cpu()[:n]   # [n, 1, 7, 7]
    attn_s = attn_student.detach().cpu()[:n]    # [n, 1, 7, 7]
    imgs_np = imgs[:n].detach().cpu().numpy()

    fig, axes = plt.subplots(3, n, figsize=(n * 1.4, 5), squeeze=False)
    label_names = ["CHF", "Normal", "Pneumonia"]

    for i in range(n):
        img_disp = imgs_np[i].transpose(1, 2, 0)
        img_disp = img_disp * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_disp = np.clip(img_disp, 0, 1)

        # Implementation note.
        axes[0, i].imshow(img_disp)
        axes[0, i].set_title(f"GT: {label_names[labels[i]]}", fontsize=7)
        axes[0, i].axis("off")

        # Model setup.
        axes[1, i].imshow(attn_t[i, 0].numpy(), cmap="jet", vmin=0, vmax=1)
        axes[1, i].set_title("Teacher A_T", fontsize=7)
        axes[1, i].axis("off")

        # Model setup.
        axes[2, i].imshow(attn_s[i, 0].numpy(), cmap="jet", vmin=0, vmax=1)
        axes[2, i].set_title("Student A_S", fontsize=7)
        axes[2, i].axis("off")

    fig.suptitle(f"Epoch {epoch} — Teacher vs Student Attention", fontsize=9)
    path = save_dir / f"attn_comparison_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] Teacher vs Student attention: {path.name}")


# Implementation note.
def save_best(student, metrics, save_dir, prefix="distilled"):
    """Compute classification metrics."""
    auc_val = metrics["auc"]
    acc_val = metrics["acc"]
    loss_val = metrics["loss"]

    path = save_dir / f"{prefix}_best_model.pth"
    state = student.module.state_dict() if isinstance(student, nn.DataParallel) else student.state_dict()
    torch.save(state, path)
    log.info(f"  [Save] (acc={acc_val:.4f}, auc={auc_val:.4f}, loss={loss_val:.4f}): {path.name}")
    return path


# Implementation note.
best_auc = 0.0
epochs_no_improve = 0
history = {k: [] for k in [
    "train_loss", "train_task", "train_distill", "train_acc",
    "val_loss", "val_task", "val_distill", "val_acc", "val_auc",
    "val_auc_chf", "val_auc_normal", "val_auc_pneumonia", "lr",
]}

log.info(f"\n{'=' * 60}\n"
         f"info \n"
         f"  - epochs      = {N_EPOCHS}\n"
         f"  - distill_w   = cosine(0→{DISTILL_PEAK}→{DISTILL_FINAL}, warmup={DISTILL_WARMUP}ep)\n"
         f"  - temperature = {DISTILL_TEMP}\n"
         f"  - lr         = {DISTILL_LR}\n"
         f"  - patience   = {DISTILL_PATIENCE} (early stopping)\n"
         f"{'=' * 60}")
t0 = time.time()

for epoch in range(1, N_EPOCHS + 1):
    # Training loop handling.
    criterion.set_epoch(epoch)   # 1-indexed, set_epoch schedule
    lr = optimizer.param_groups[0]["lr"]

    # ── Train ────────────────────────────────────────────────────────────────
    train_metrics = train_one_epoch(
        mimic_train_loader, teacher, student, criterion, optimizer, device, epoch
)
    scheduler.step()

    log.info(
        f"  Train  loss={train_metrics['loss']:.4f}  "
        f"task={train_metrics['task']:.4f}  "
        f"dist={train_metrics['distill']:.4f}  "
        f"acc={train_metrics['acc']:.4f}  "
        f"λ={criterion.distill_weight:.2f}"
)

    # ── Validate ─────────────────────────────────────────────────────────────
    val_metrics = validate(mimic_test_loader, teacher, student, criterion, device, phase="Val")
    auc_list = val_metrics["auc_per_class"]

    log.info(
        f"  Val    loss={val_metrics['loss']:.4f}  "
        f"task={val_metrics['task']:.4f}  "
        f"dist={val_metrics['distill']:.4f}  "
        f"acc={val_metrics['acc']:.4f}  "
        f"auc={val_metrics['auc']:.4f}  "
        f"(CHF={auc_list[0]:.3f}, Normal={auc_list[1]:.3f}, Pneumonia={auc_list[2]:.3f})"
)

    # ── TensorBoard ──────────────────────────────────────────────────────────
    w = writer
    w.add_scalar("Loss/train", train_metrics["loss"], epoch)
    w.add_scalar("Loss/train_task", train_metrics["task"], epoch)
    w.add_scalar("Loss/train_distill", train_metrics["distill"], epoch)
    w.add_scalar("Acc/train", train_metrics["acc"], epoch)
    w.add_scalar("Loss/val", val_metrics["loss"], epoch)
    w.add_scalar("Loss/val_task", val_metrics["task"], epoch)
    w.add_scalar("Loss/val_distill", val_metrics["distill"], epoch)
    w.add_scalar("Acc/val", val_metrics["acc"], epoch)
    w.add_scalar("AUC/val", val_metrics["auc"], epoch)
    w.add_scalar("AUC/val_chf", auc_list[0], epoch)
    w.add_scalar("AUC/val_normal", auc_list[1], epoch)
    w.add_scalar("AUC/val_pneumonia", auc_list[2], epoch)
    w.add_scalar("LR", lr, epoch)

    # Visualization handling.
    if epoch % VIZ_FREQ == 0:
        save_attention_comparison(
            teacher, student, mimic_test_loader, device, epoch, save_dir,
            num_samples=VIZ_NUM_SAMPLES
)

    # Implementation note.
    if val_metrics["auc"] > best_auc:
        best_auc = val_metrics["auc"]
        epochs_no_improve = 0
        save_best(student, val_metrics, save_dir)
        log.info(f"  [Save] [*] best AUC={best_auc:.4f}")
    else:
        epochs_no_improve += 1
        log.info(f"  [no-improve #{epochs_no_improve}/{DISTILL_PATIENCE}]")

    if epochs_no_improve >= DISTILL_PATIENCE:
        log.info(f"\n  [Early Stopping] info {DISTILL_PATIENCE} info .")
        break

    # Implementation note.
    for k, v in {
        "train_loss": train_metrics["loss"],
        "train_task": train_metrics["task"],
        "train_distill": train_metrics["distill"],
        "train_acc": train_metrics["acc"],
        "val_loss": val_metrics["loss"],
        "val_task": val_metrics["task"],
        "val_distill": val_metrics["distill"],
        "val_acc": val_metrics["acc"],
        "val_auc": val_metrics["auc"],
        "val_auc_chf": auc_list[0],
        "val_auc_normal": auc_list[1],
        "val_auc_pneumonia": auc_list[2],
        "lr": lr,
    }.items():
        history[k].append(v)

    elapsed = time.time() - t0
    log.info(f"  [time] {elapsed:.0f}s ({elapsed / epoch:.1f}s/epoch)  best_auc={best_auc:.4f}")

# Model setup.
best_path = save_dir / "distilled_best_model.pth"
if best_path.exists():
    log.info(f"\nStudent: {best_path.name} (auc={best_auc:.4f})")
    state = torch.load(best_path, map_location=device)
    student.load_state_dict(state)

# Implementation note.
import json
history_path = save_dir / "training_history.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
log.info(f"\n[DONE] info ！best_auc={best_auc:.4f}, info {save_dir}")

# Implementation note.
final_path = save_dir / "distilled_final_model.pth"
state = student.module.state_dict() if isinstance(student, nn.DataParallel) else student.state_dict()
torch.save(state, final_path)
log.info(f"  Info: {final_path.name}")
