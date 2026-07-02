"""
Phase 2.5: Teacher 三流融合预训练（Vision + Text + Gaze）
=========================================================
目标：让 Teacher 在三种模态的联合监督下，学到医生真实的视觉注意力分布。

训练逻辑：
    X + T + G → Teacher(X, T, G) → logits
    Loss = CrossEntropy(logits, y)           ← 唯一的任务损失
    ← Backbone + GazeEncoder + TriModalAttn + Classifier 全开梯度

三流融合流程：
    Stage 1 — Gaze 门控：G_e → G_w ∈ [0,1]^{7×7}，空间门控 F_V
    Stage 2 — 文本交叉注意力：Q=F_T, K/V=G_w·F_V，einsum 对齐图文
    Stage 3 — 能量聚合：E=(F_V⊙G_w⊙A)^2.mean(C) → A_T

Teacher 进修完成后：
    1. 其 A_T 已融合医生真实眼动、文本语义、图像视觉三大信号
    2. 可作为"标准答案"提供给 Student 进行蒸馏
"""

import os
import sys
import time
import random
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tocard.config import (
    DATA_DIR, BATCH_SIZE, NUM_WORKERS,
    BACKBONE, NUM_CLASSES,
    USE_WEIGHTED_LOSS,
    SEED, DEVICE,
    MIMIC_REPORTS_FILE,
    TEACHER_OUTPUT_DIR,
    TEACHER_N_EPOCHS, TEACHER_LR, TEACHER_WD,
    TEACHER_FREEZE_BACKBONE, TEACHER_FREEZE_MODULATOR,
    TEACHER_SAVE_BEST_BY, TEACHER_PATIENCE,
)
from tocard.data.data_prep import build_mimic_loaders, compute_class_weights_for_loss
from tocard.models.teacher_model import TeacherModel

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

# ── 输出目录 ──────────────────────────────────────────────────────────────────
save_dir = Path(TEACHER_OUTPUT_DIR) / "teacher_gaze_tri"
save_dir.mkdir(parents=True, exist_ok=True)
writer = SummaryWriter(save_dir)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(save_dir / "train_teacher_gaze.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── 数据 ─────────────────────────────────────────────────────────────────────
log.info("加载 MIMIC 数据集（use_text=True，接收图像+文本+真实Gaze热图）...")
try:
    mimic_train_loader, mimic_test_loader = build_mimic_loaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        use_text=True,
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
    log.info(f"类别权重: CHF={cls_weights[0]:.3f}, Normal={cls_weights[1]:.3f}, Pneumonia={cls_weights[2]:.3f}")
else:
    cls_weights = None

# ── 三流 Teacher 模型 ─────────────────────────────────────────────────────────
log.info(f"构建三流 Teacher（freeze_backbone={TEACHER_FREEZE_BACKBONE}, "
         f"freeze_modulator={TEACHER_FREEZE_MODULATOR}）")
teacher = TeacherModel(
    backbone=BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=True,
    freeze_backbone=TEACHER_FREEZE_BACKBONE,
    freeze_modulator=TEACHER_FREEZE_MODULATOR,
    gaze_size=56,
).to(device)

t_info = teacher.describe()
log.info(f"  Backbone: {t_info['backbone']}, feat_ch={t_info['feature_channels']}")
log.info(f"  GazeEncoder: {t_info['gaze_encoder_params']:,}")
log.info(f"  TriModalAttn: {t_info['attention_modulator_params']:,}")
log.info(f"  总参数: {t_info['total_params']:,}  "
         f"可训练: {t_info['trainable_params']:,}  "
         f"冻结: {t_info['frozen_params']:,}")

# ── 多卡支持 ─────────────────────────────────────────────────────────────────
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    teacher = nn.DataParallel(teacher)
    log.info(f"  已启用 DataParallel，共 {torch.cuda.device_count()} GPU")

# ── 损失 & 优化器 & 调度器 ────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss(weight=cls_weights)
criterion = criterion.to(device)

trainable_params = [p for p in teacher.parameters() if p.requires_grad]
optimizer = optim.AdamW(trainable_params, lr=TEACHER_LR, weight_decay=TEACHER_WD)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TEACHER_N_EPOCHS, eta_min=1e-6)
log.info(f"优化器: AdamW(lr={TEACHER_LR}, wd={TEACHER_WD}, "
         f"参数量={sum(p.numel() for p in trainable_params):,}), "
         f"scheduler: CosineAnnealing(T_max={TEACHER_N_EPOCHS})")

# ── 指标计算 ─────────────────────────────────────────────────────────────────
LABEL_NAMES = ["CHF", "Normal", "Pneumonia"]


def compute_metrics(gt_labels: np.ndarray, pd_probs: np.ndarray):
    """多分类 AUC、Accuracy、Per-Class AUC"""
    n_classes = pd_probs.shape[1]
    gt_bin = label_binarize(gt_labels, classes=list(range(n_classes)))
    auc_per_class = {}
    for i in range(n_classes):
        if gt_bin[:, i].sum() == 0:
            auc_per_class[i] = float("nan")
        else:
            fpr, tpr, _ = roc_curve(gt_bin[:, i], pd_probs[:, i])
            auc_per_class[i] = auc(fpr, tpr)
    auc_list = [auc_per_class[i] for i in range(n_classes)]
    auc_macro = np.nanmean(auc_list)
    pred = pd_probs.argmax(axis=1)
    acc = (pred == gt_labels).mean()
    return acc, auc_macro, auc_list


# ── 三流 Attention 可视化 ────────────────────────────────────────────────────
def save_tri_attention_visualization(model, loader, device, epoch, save_dir, num_samples=12):
    """
    保存三流 Teacher 的 A_T 热图（叠加在原图上），
    直观展示：Gaze+Text+Vision 三流融合后的医生级注意力聚焦。
    """
    import matplotlib.pyplot as plt

    model.eval()
    imgs, labels, gaze, texts = next(iter(loader))
    imgs = imgs.to(device)
    gaze = gaze.to(device)
    texts = list(texts)
    n = min(num_samples, imgs.size(0))

    with torch.no_grad():
        _, attn = model(imgs[:n], texts[:n], gaze[:n], return_attn=True)

    attn_np = attn.detach().cpu().numpy()[:n]
    imgs_np = imgs[:n].cpu().numpy()
    gaze_np = gaze[:n].cpu().numpy()

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows * 3, cols, figsize=(cols * 2.5, rows * 7.5), squeeze=False)
    fig.suptitle(
        f"Epoch {epoch} - Tri-Modal Teacher Attention A_T\n"
        f"(Vision x Gaze Gating x Text Cross-Attn)",
        fontsize=10, fontweight="bold"
    )

    for i in range(n):
        r, c = divmod(i, cols)
        img_disp = imgs_np[i].transpose(1, 2, 0)
        img_disp = img_disp * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_disp = np.clip(img_disp, 0, 1)

        # Row 0: 原图 + GT label
        axes[r * 3, c].imshow(img_disp)
        axes[r * 3, c].set_title(f"{LABEL_NAMES[labels[i]]}", fontsize=8)
        axes[r * 3, c].axis("off")

        # Row 1: 原始 Gaze 热图（56×56 上采样显示）
        axes[r * 3 + 1, c].imshow(img_disp)
        g_raw = gaze_np[i]
        if g_raw.ndim == 3:
            g_raw = g_raw[0]  # [56,56]
        g_up = np.repeat(np.repeat(g_raw, 4, axis=0), 4, axis=1)  # 56→224
        axes[r * 3 + 1, c].imshow(g_up, cmap="hot", alpha=0.7, vmin=0, vmax=1)
        axes[r * 3 + 1, c].set_title("Gaze (doctor fixation)", fontsize=8)
        axes[r * 3 + 1, c].axis("off")

        # Row 2: A_T 最终热图（融合结果）
        axes[r * 3 + 2, c].imshow(img_disp)
        heat = attn_np[i, 0]
        heat_up = np.repeat(np.repeat(heat, 32, axis=0), 32, axis=1)  # 7→224
        axes[r * 3 + 2, c].imshow(heat_up, cmap="jet", alpha=0.6, vmin=0, vmax=1)
        axes[r * 3 + 2, c].set_title("A_T (tri-modal)", fontsize=8)
        axes[r * 3 + 2, c].axis("off")

    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        for row in range(3):
            axes[r * 3 + row, c].axis("off")

    plt.tight_layout()
    path = save_dir / f"tri_attn_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] 保存三流 Teacher attention: {path.name}")


# ── 训练单 epoch ─────────────────────────────────────────────────────────────
def train_one_epoch(loader, model, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for imgs, labels, gaze, texts in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        gaze = gaze.to(device)
        texts = list(texts)

        # 三流前向：images + texts + gaze
        logits, _ = model(imgs, texts, gaze, return_attn=True)
        loss = criterion(logits, labels)

        # NaN 检测：防止数值崩溃
        if not torch.isfinite(loss):
            log.warning(f"  !! Loss={loss.item():.6f} (NaN/Inf), skipping step")
            continue

        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪（防止 Attention 模块梯度爆炸）
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if not torch.isfinite(grad_norm):
            log.warning(f"  GNan/Inf grad_norm={grad_norm:.2f}, skipping")
            continue

        optimizer.step()

        pred = logits.argmax(dim=1)
        total_correct += (pred == labels).sum().item()
        total_count += labels.size(0)
        total_loss += loss.item() * labels.size(0)
        pbar.set_postfix(loss=loss.item(), acc=total_correct / total_count, gn=round(float(grad_norm), 2))

    return {
        "loss": total_loss / total_count,
        "acc": total_correct / total_count,
    }


# ── 验证 ─────────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(loader, model, criterion, device, phase="Val"):
    model.eval()
    all_labels, all_probs = [], []
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    pbar = tqdm(loader, desc=phase, leave=False)

    for imgs, labels, gaze, texts in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        gaze = gaze.to(device)
        texts = list(texts)

        logits, _ = model(imgs, texts, gaze, return_attn=True)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)

        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_count += labels.size(0)
        total_loss += loss.item() * labels.size(0)
        pbar.set_postfix(loss=total_loss / total_count, acc=total_correct / total_count)

    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    acc, auc_macro, auc_list = compute_metrics(all_labels, all_probs)

    return {
        "loss": total_loss / total_count,
        "acc": acc,
        "auc": auc_macro,
        "auc_per_class": auc_list,
    }


# ── 保存模型 ─────────────────────────────────────────────────────────────────
def save_checkpoint(model, metrics, save_dir, prefix="teacher_gaze_tri"):
    path = save_dir / f"{prefix}_best_model.pth"
    state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(state, path)
    return path


# ── 训练主循环 ────────────────────────────────────────────────────────────────
best_auc = 0.0
best_acc = 0.0
epochs_no_improve = 0          # Early Stopping 计数器
epochs_since_best = 0
history = {k: [] for k in [
    "train_loss", "train_acc",
    "val_loss", "val_acc", "val_auc",
    "val_auc_chf", "val_auc_normal", "val_auc_pneumonia",
    "lr",
]}

log.info(f"\n{'=' * 60}\n"
         f"开始三流 Teacher 预训练\n"
         f"  - epochs       = {TEACHER_N_EPOCHS}\n"
         f"  - freeze_backbone = {TEACHER_FREEZE_BACKBONE}\n"
         f"  - freeze_modulator= {TEACHER_FREEZE_MODULATOR}\n"
         f"  - lr           = {TEACHER_LR}\n"
         f"  - patience     = {TEACHER_PATIENCE} (early stopping)\n"
         f"  - save_by      = {TEACHER_SAVE_BEST_BY}\n"
         f"{'=' * 60}")
t0 = time.time()

for epoch in range(1, TEACHER_N_EPOCHS + 1):
    lr = optimizer.param_groups[0]["lr"]

    # ── Train ───────────────────────────────────────────────────────────────
    train_metrics = train_one_epoch(
        mimic_train_loader, teacher, criterion, optimizer, device, epoch
    )
    scheduler.step()

    log.info(
        f"  Train  loss={train_metrics['loss']:.4f}  acc={train_metrics['acc']:.4f}"
    )

    # ── Validate ─────────────────────────────────────────────────────────────
    val_metrics = validate(mimic_test_loader, teacher, criterion, device, phase="Val")
    auc_list = val_metrics["auc_per_class"]

    log.info(
        f"  Val    loss={val_metrics['loss']:.4f}  "
        f"acc={val_metrics['acc']:.4f}  "
        f"auc={val_metrics['auc']:.4f}  "
        f"(CHF={auc_list[0]:.3f}, Normal={auc_list[1]:.3f}, Pneumonia={auc_list[2]:.3f})"
    )

    # ── TensorBoard ──────────────────────────────────────────────────────────
    w = writer
    w.add_scalar("Loss/train", train_metrics["loss"], epoch)
    w.add_scalar("Acc/train", train_metrics["acc"], epoch)
    w.add_scalar("Loss/val", val_metrics["loss"], epoch)
    w.add_scalar("Acc/val", val_metrics["acc"], epoch)
    w.add_scalar("AUC/val", val_metrics["auc"], epoch)
    w.add_scalar("AUC/val_chf", auc_list[0], epoch)
    w.add_scalar("AUC/val_normal", auc_list[1], epoch)
    w.add_scalar("AUC/val_pneumonia", auc_list[2], epoch)
    w.add_scalar("LR", lr, epoch)

    # ── 三流可视化（每 5 个 epoch）──────────────────────────────────────────
    if epoch % 5 == 0:
        save_tri_attention_visualization(
            teacher, mimic_test_loader, device, epoch, save_dir, num_samples=12
        )

    # ── 保存最佳模型 & Early Stopping ─────────────────────────────────────────
    do_save = False
    if TEACHER_SAVE_BEST_BY == "auc":
        do_save = val_metrics["auc"] > best_auc
        if do_save:
            best_auc = val_metrics["auc"]
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
    else:
        do_save = val_metrics["acc"] > best_acc
        if do_save:
            best_acc = val_metrics["acc"]
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

    if do_save:
        path = save_checkpoint(teacher, val_metrics, save_dir, prefix="teacher_gaze_tri")
        log.info(f"  [Save] [*] 新最佳模型 (acc={val_metrics['acc']:.4f}, "
                 f"auc={val_metrics['auc']:.4f}): {path.name}")
    else:
        log.info(f"  [no-improve #{epochs_no_improve}/{TEACHER_PATIENCE}]")

    # ── Early Stopping ───────────────────────────────────────────────────────
    if epochs_no_improve >= TEACHER_PATIENCE:
        log.info(f"\n  [Early Stopping] 连续 {TEACHER_PATIENCE} 轮无提升，停止训练。")
        log.info(f"  最佳 AUC: {best_auc:.4f}，最佳 Acc: {best_acc:.4f}")
        break

    # ── 保存最后一轮模型 ─────────────────────────────────────────────────────
    if epoch == TEACHER_N_EPOCHS:
        last_path = save_checkpoint(teacher, val_metrics, save_dir, prefix="teacher_gaze_tri_last")

    # ── 历史记录 ──────────────────────────────────────────────────────────────
    for k, v in {
        "train_loss": train_metrics["loss"],
        "train_acc": train_metrics["acc"],
        "val_loss": val_metrics["loss"],
        "val_acc": val_metrics["acc"],
        "val_auc": val_metrics["auc"],
        "val_auc_chf": auc_list[0],
        "val_auc_normal": auc_list[1],
        "val_auc_pneumonia": auc_list[2],
        "lr": lr,
    }.items():
        history[k].append(v)

    elapsed = time.time() - t0
    log.info(f"  [time] {elapsed:.0f}s ({elapsed / epoch:.1f}s/epoch)  "
             f"best_auc={best_auc:.4f}")

# ── 结束时加载最佳模型（防止最后几轮破坏权重）─────────────────────────────
best_path = save_dir / "teacher_gaze_tri_best_model.pth"
if best_path.exists():
    log.info(f"\n加载最佳模型: {best_path.name} (auc={best_auc:.4f})")
    state = torch.load(best_path, map_location=device)
    teacher.load_state_dict(state)

# ── 保存训练历史 ─────────────────────────────────────────────────────────────
history_path = save_dir / "training_history.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
log.info(f"\n[DONE] 三流 Teacher 预训练完成！best_auc={best_auc:.4f}")
log.info(f"  模型保存于: {save_dir}")
log.info(f"  运行日志:   {save_dir / 'train_teacher_gaze.log'}")
log.info(f"  训练曲线:   tensorboard --logdir={save_dir}")
