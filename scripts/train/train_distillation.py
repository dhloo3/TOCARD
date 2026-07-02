"""
Phase 3: 蒸馏训练脚本
======================
核心逻辑：
    Teacher（冻结）: X + T → A_T（高质量注意力图）
    Student（可训练）: X → A_S + ŷ_S
    Loss: L_total = L_task + λ_distill * L_attention_distill

Teacher 在蒸馏开始前必须已单独训练（或使用预训练权重）。
Student 与 Phase 2 一致，但额外接收 A_T 作为监督目标。

验证指标：
    - Student val_acc / val_auc（与 Phase 2 baseline 对比）
    - L_distill 下降趋势（蒸馏是否有效）
    - Teacher vs Student attention 可视化（核心对比图）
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

# ── 本地模块 ─────────────────────────────────────────────────────────────────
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

# ── 随机种子 ─────────────────────────────────────────────────────────────────
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# ── 设备 ─────────────────────────────────────────────────────────────────────
_eff_dev = DEVICE
if _eff_dev == "cuda" and not torch.cuda.is_available():
    _eff_dev = "mps" if torch.backends.mps.is_available() else "cpu"
device = torch.device(_eff_dev)
print(f"[INFO] 使用设备: {device}" +
      (f" ({torch.cuda.get_device_name(0)})" if _eff_dev == "cuda" else ""))

# ── 蒸馏超参数（来自 config.py）──────────────────────────────────────────────
# TEACHER_WEIGHTS 已在 config 中定义，留空则从零初始化 Teacher
# DISTILL_WEIGHT, TEMP, DISTILL_LR 已在 config 中定义
TEACHER_BACKBONE = BACKBONE   # Teacher backbone（建议与 Student 相同）
STUDENT_BACKBONE  = BACKBONE  # Student backbone（Phase 2 同款）

# ── 输出目录 ─────────────────────────────────────────────────────────────────
# 根据 Teacher 类型 + Student 是否预训练自动区分路径，互不覆盖
teacher_tag = f"teacher_{DISTILL_TEACHER}"
student_tag = "scratch" if not USE_PRETRAINED_BACKBONE else "pretrained"
save_dir = Path(OUTPUT_DIR).parent / "phase3_distillation" / teacher_tag / student_tag
save_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] Teacher: {DISTILL_TEACHER} | Student预训练: {USE_PRETRAINED_BACKBONE}")
print(f"[INFO] 输出目录: {save_dir}")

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

# ── 数据（use_text=True，让 Dataset 返回真实/模板文本）────────────────────────
log.info("加载 MIMIC 数据集（use_text=True 以便 Teacher 接收报告）...")
try:
    mimic_train_loader, mimic_test_loader = build_mimic_loaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        use_text=True,   # Teacher 需要文本
        reports_file=MIMIC_REPORTS_FILE,
    )
    log.info(f"  train batches: {len(mimic_train_loader)},  test batches: {len(mimic_test_loader)}")
except FileNotFoundError as e:
    log.error(f"数据加载失败: {e}")
    sys.exit(1)

mimic_labels = mimic_train_loader.dataset.labels

# ── 类别权重 ─────────────────────────────────────────────────────────────────
if USE_WEIGHTED_LOSS:
    cls_weights = compute_class_weights_for_loss(mimic_labels, mode="inverse_freq")
    cls_weights = cls_weights.to(device)
    log.info(f"类别权重: {cls_weights.cpu().tolist()}")
else:
    cls_weights = None

# ── Teacher（冻结）────────────────────────────────────────────────────────────
log.info(f"构建 Teacher: backbone={TEACHER_BACKBONE}, num_classes={NUM_CLASSES}")
teacher = TeacherModel(
    backbone=TEACHER_BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=True,
    freeze_backbone=True,
    freeze_modulator=True,  # Teacher 全部冻结，不给任何梯度
    gaze_size=56,
).to(device)

if TEACHER_WEIGHTS and os.path.exists(TEACHER_WEIGHTS):
    state = torch.load(TEACHER_WEIGHTS, map_location=device, weights_only=True)
    teacher.load_state_dict(state, strict=False)
    log.info(f"  从 {TEACHER_WEIGHTS} 加载 Teacher 预训练权重")
else:
    log.warning(f"  未找到 Teacher 预训练权重 ({TEACHER_WEIGHTS})，使用随机初始化 Teacher（建议先训练 Teacher）")

teacher.freeze_all()   # 确保全部冻结
teacher.eval()

t_info = teacher.describe()
log.info(f"  Teacher 总参数: {t_info['total_params']:,}  可训练: {t_info['trainable_params']:,}")

# ── Student（可训练）──────────────────────────────────────────────────────────
# pretrained 由 USE_PRETRAINED_BACKBONE 开关控制：
#   True  → ImageNet 预训练 backbone（config 中 USE_PRETRAINED_BACKBONE=True）
#   False → 随机初始化 backbone（config 中 USE_PRETRAINED_BACKBONE=False）
log.info(f"构建 Student: backbone={STUDENT_BACKBONE}, pretrained={USE_PRETRAINED_BACKBONE}, num_classes={NUM_CLASSES}")
student = StudentModel(
    backbone=STUDENT_BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=USE_PRETRAINED_BACKBONE,
    freeze_backbone=FREEZE_BACKBONE,
).to(device)

s_info = student.describe()
log.info(f"  Student 总参数: {s_info['total_params']:,}  可训练: {s_info['trainable_params']:,}")

# ── 加载 Student 预训练权重（独立判断，不依赖 USE_PRETRAINED_BACKBONE）───────
if STUDENT_WEIGHTS and os.path.exists(STUDENT_WEIGHTS):
    stu_state = torch.load(STUDENT_WEIGHTS, map_location=device, weights_only=True)
    student.load_state_dict(stu_state, strict=False)
    log.info(f"  [*] 已加载 Student 权重: {STUDENT_WEIGHTS}")
else:
    log.info(f"  [~] 未找到学生权重，使用 backbone={'ImageNet预训练' if USE_PRETRAINED_BACKBONE else '随机初始化'}")

# ── 组合损失 ─────────────────────────────────────────────────────────────────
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
log.info(f"蒸馏损失: task_weight=1.0, λ=cosine(0→{DISTILL_PEAK}→{DISTILL_FINAL}, warmup={DISTILL_WARMUP}ep), temperature={DISTILL_TEMP}")

# ── 优化器（只优化 Student）───────────────────────────────────────────────────
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, student.parameters()),
    lr=DISTILL_LR,
    weight_decay=WEIGHT_DECAY,
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)
log.info(f"Student 优化器: AdamW(lr={DISTILL_LR}, wd={WEIGHT_DECAY}), scheduler: CosineAnnealing(T_max={N_EPOCHS})")

# ── 多卡支持 ─────────────────────────────────────────────────────────────────
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    teacher = nn.DataParallel(teacher)
    student = nn.DataParallel(student)
    log.info(f"  已启用 DataParallel，共 {torch.cuda.device_count()} GPU")

# ── 辅助函数 ─────────────────────────────────────────────────────────────────
def compute_metrics(gt_labels, pd_probs):
    """计算多分类 AUC、Accuracy"""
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


# ── 单 epoch 训练（Teacher 冻结，Student 可训练）──────────────────────────────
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
        texts = list(texts)   # texts 已是 list[str]（DataLoader 返回的）

        # ── Teacher 前向（冻结，no_grad）─────────────────────────────────
        with torch.no_grad():
            _, attn_teacher = teacher(imgs, texts, gaze, return_attn=True)   # [B, 1, 7, 7]

        # ── Student 前向 ────────────────────────────────────────────────
        logits_student, attn_student = student(imgs, return_attn=True)   # [B, 3], [B, 1, 7, 7]

        # ── 蒸馏损失 ───────────────────────────────────────────────────
        loss_dict = criterion(logits_student, labels, attn_student, attn_teacher)
        loss = loss_dict["total"]

        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止蒸馏初期不稳定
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


# ── 验证（只跑 Student）──────────────────────────────────────────────────────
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


# ── Teacher vs Student Attention 可视化 ─────────────────────────────────────
def save_attention_comparison(teacher, student, loader, device, epoch, save_dir, num_samples=8):
    """
    核心可视化：Teacher attention (A_T) vs Student attention (A_S) 对比。
    同一行三列：原图 | Teacher 热图 | Student 热图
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

        # 第 0 行：原图
        axes[0, i].imshow(img_disp)
        axes[0, i].set_title(f"GT: {label_names[labels[i]]}", fontsize=7)
        axes[0, i].axis("off")

        # 第 1 行：Teacher attention
        axes[1, i].imshow(attn_t[i, 0].numpy(), cmap="jet", vmin=0, vmax=1)
        axes[1, i].set_title("Teacher A_T", fontsize=7)
        axes[1, i].axis("off")

        # 第 2 行：Student attention
        axes[2, i].imshow(attn_s[i, 0].numpy(), cmap="jet", vmin=0, vmax=1)
        axes[2, i].set_title("Student A_S", fontsize=7)
        axes[2, i].axis("off")

    fig.suptitle(f"Epoch {epoch} — Teacher vs Student Attention", fontsize=9)
    path = save_dir / f"attn_comparison_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] 保存 Teacher vs Student attention: {path.name}")


# ── 保存最佳模型 ─────────────────────────────────────────────────────────────
def save_best(student, metrics, save_dir, prefix="distilled"):
    """按 AUC 保存最佳 Student 模型"""
    auc_val = metrics["auc"]
    acc_val = metrics["acc"]
    loss_val = metrics["loss"]

    path = save_dir / f"{prefix}_best_model.pth"
    state = student.module.state_dict() if isinstance(student, nn.DataParallel) else student.state_dict()
    torch.save(state, path)
    log.info(f"  [Save] 保存最佳模型 (acc={acc_val:.4f}, auc={auc_val:.4f}, loss={loss_val:.4f}): {path.name}")
    return path


# ── 训练主循环 ───────────────────────────────────────────────────────────────
best_auc = 0.0
epochs_no_improve = 0
history = {k: [] for k in [
    "train_loss", "train_task", "train_distill", "train_acc",
    "val_loss", "val_task", "val_distill", "val_acc", "val_auc",
    "val_auc_chf", "val_auc_normal", "val_auc_pneumonia", "lr",
]}

log.info(f"\n{'=' * 60}\n"
         f"开始蒸馏训练\n"
         f"  - epochs      = {N_EPOCHS}\n"
         f"  - distill_w   = cosine(0→{DISTILL_PEAK}→{DISTILL_FINAL}, warmup={DISTILL_WARMUP}ep)\n"
         f"  - temperature = {DISTILL_TEMP}\n"
         f"  - lr         = {DISTILL_LR}\n"
         f"  - patience   = {DISTILL_PATIENCE} (early stopping)\n"
         f"{'=' * 60}")
t0 = time.time()

for epoch in range(1, N_EPOCHS + 1):
    # 更新 distill_weight（余弦退火，warmup 2 epoch 后开始衰减）
    criterion.set_epoch(epoch)   # 1-indexed，直接传给 set_epoch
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

    # ── 可视化（每 VIZ_FREQ 个 epoch）────────────────────────────────────────
    if epoch % VIZ_FREQ == 0:
        save_attention_comparison(
            teacher, student, mimic_test_loader, device, epoch, save_dir,
            num_samples=VIZ_NUM_SAMPLES
        )

    # ── 保存最佳模型 & Early Stopping ─────────────────────────────────────────
    if val_metrics["auc"] > best_auc:
        best_auc = val_metrics["auc"]
        epochs_no_improve = 0
        save_best(student, val_metrics, save_dir)
        log.info(f"  [Save] [*] 新最佳 AUC={best_auc:.4f}")
    else:
        epochs_no_improve += 1
        log.info(f"  [no-improve #{epochs_no_improve}/{DISTILL_PATIENCE}]")

    if epochs_no_improve >= DISTILL_PATIENCE:
        log.info(f"\n  [Early Stopping] 连续 {DISTILL_PATIENCE} 轮无提升，停止蒸馏。")
        break

    # ── 历史记录 ──────────────────────────────────────────────────────────────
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

# ── 结束时加载最佳 Student 模型 ─────────────────────────────────────────────
best_path = save_dir / "distilled_best_model.pth"
if best_path.exists():
    log.info(f"\n加载最佳 Student: {best_path.name} (auc={best_auc:.4f})")
    state = torch.load(best_path, map_location=device)
    student.load_state_dict(state)

# ── 保存训练历史 ─────────────────────────────────────────────────────────────
import json
history_path = save_dir / "training_history.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
log.info(f"\n[DONE] 蒸馏完成！best_auc={best_auc:.4f}，模型保存于 {save_dir}")

# ── 保存最终模型 ─────────────────────────────────────────────────────────────
final_path = save_dir / "distilled_final_model.pth"
state = student.module.state_dict() if isinstance(student, nn.DataParallel) else student.state_dict()
torch.save(state, final_path)
log.info(f"  最终模型: {final_path.name}")
