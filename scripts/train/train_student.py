"""
Train the image-only student baseline.

The script trains a visual backbone with a classification head and an attention
head, logs metrics, saves checkpoints, and optionally visualizes attention maps.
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
)
from tocard.data.data_prep import build_mimic_loaders, build_chexpert_loader, build_weighted_sampler, compute_class_weights_for_loss
from tocard.models.student_model import StudentModel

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
import torch as _torch
_cuda_ok = _torch.cuda.is_available()
_cpu_fallback = "mps" if _torch.backends.mps.is_available() else "cpu"
_effective = DEVICE if (_cuda_ok or DEVICE == "cpu") else _cpu_fallback
device = _torch.device(_effective)
print(f"[INFO] Info: {device}" + (f" ({_torch.cuda.get_device_name(0)})" if _effective == "cuda" else ""))

# Implementation note.
# Implementation note.
suffix = "scratch" if not USE_PRETRAINED_BACKBONE else "pretrained"
save_dir = Path(OUTPUT_DIR) / suffix
save_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] Info: USE_PRETRAINED_BACKBONE={USE_PRETRAINED_BACKBONE}")
print(f"[INFO] Info: {save_dir}")

(writer,) = (SummaryWriter(save_dir),)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(save_dir / "train.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# Implementation note.
print("[INFO] Loading MIMIC data...")
try:
    mimic_train_loader, mimic_test_loader = build_mimic_loaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        use_text=False,
)
    print(f"  train batches: {len(mimic_train_loader)},  test batches: {len(mimic_test_loader)}")
except FileNotFoundError as e:
    log.error(f"Info: {e}")
    log.error("Info: 1) info  2) mimic_part_jpg/ info  3) info  data_prep.py")
    sys.exit(1)

mimic_labels = mimic_train_loader.dataset.labels

# Implementation note.
if USE_WEIGHTED_LOSS:
    weights = compute_class_weights_for_loss(mimic_labels, mode="inverse_freq")
    weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    log.info(f"info  CrossEntropyLoss Info: {weights.cpu().tolist()}")
else:
    criterion = nn.CrossEntropyLoss()

# Implementation note.
log.info(f"Info: backbone={BACKBONE}, num_classes={NUM_CLASSES}, pretrained={USE_PRETRAINED_BACKBONE}")
model = StudentModel(
    backbone=BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=USE_PRETRAINED_BACKBONE,
    freeze_backbone=FREEZE_BACKBONE,
).to(device)

info  = model.describe()
log.info(f"  Info: {info ['total_params']:,}  Info: {info ['trainable_params']:,}")
log.info(f"  Info: {info ['feature_channels']}  Info: {info ['map_size']}×{info ['map_size']}")

if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
    log.info(f"  Using DataParallel, info {torch.cuda.device_count()} GPU")

# Implementation note.
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=INIT_LR,
    weight_decay=WEIGHT_DECAY,
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)
log.info(f"Info: AdamW(lr={INIT_LR}, wd={WEIGHT_DECAY}), scheduler: CosineAnnealing(T_max={N_EPOCHS})")

# Implementation note.
def compute_metrics(gt_labels, pd_probs):
    """Compute classification metrics."""
    gt_labels = np.array(gt_labels)
    pd_probs = np.array(pd_probs)
    n_classes = pd_probs.shape[1]
    gt_bin = label_binarize(gt_labels, classes=list(range(n_classes)))
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        if gt_bin[:, i].sum() == 0:
            roc_auc[i] = float("nan")
        else:
            fpr[i], tpr[i], _ = roc_curve(gt_bin[:, i], pd_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
    auc_list = [roc_auc[i] for i in range(n_classes)]
    auc_macro = np.nanmean(auc_list)
    pred = pd_probs.argmax(axis=1)
    acc = (pred == gt_labels).mean()
    return acc, auc_macro, auc_list, fpr, tpr


def train_one_epoch(loader, model, criterion, optimizer, device, epoch):
    model.train()
    total_loss, total_correct, total_count = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)
    for batch_idx, (imgs, labels, *_) in enumerate(pbar):
        imgs = imgs.to(device)
        labels = labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pred = logits.argmax(dim=1)
        total_correct += (pred == labels).sum().item()
        total_count += labels.size(0)
        total_loss += loss.item() * labels.size(0)
        pbar.set_postfix(loss=loss.item(), acc=total_correct / total_count)
    return total_loss / total_count, total_correct / total_count


@torch.no_grad()
def validate(loader, model, criterion, device, phase="Val"):
    model.eval()
    all_labels, all_probs = [], []
    total_loss, total_correct, total_count = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"{phase}", leave=False)
    for imgs, labels, *_, in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        logits = model(imgs)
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
    acc, auc_macro, auc_list, *_ = compute_metrics(all_labels, all_probs)
    return total_loss / total_count, acc, auc_macro, auc_list


def save_attention_grid(model, loader, device, epoch, save_dir, num_samples=16):
    """Prepare or visualize attention maps."""
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    model.eval()
    imgs, labels, _, _ = next(iter(loader))
    imgs = imgs.to(device)
    n = min(num_samples, imgs.size(0))
    logits, attn = model(imgs[:n], return_attn=True)
    attn = attn.detach().cpu()[:n]  # [n, 1, 7, 7], detach info .numpy() info 
    fig, axes = plt.subplots(3, n, figsize=(n * 1.5, 5), squeeze=False)
    label_names = ["CHF", "Normal", "Pneumonia"]
    for i in range(n):
        # Implementation note.
        img_np = imgs[i].cpu().numpy().transpose(1, 2, 0)
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)
        axes[0, i].imshow(img_np)
        axes[0, i].set_title(f"GT: {label_names[labels[i]]}", fontsize=7)
        axes[0, i].axis("off")
        # Attention-flow handling.
        heat = attn[i, 0].numpy()  # info  detach, info  numpy
        axes[1, i].imshow(heat, cmap="jet", vmin=0, vmax=1)
        axes[1, i].axis("off")
        # Implementation note.
        axes[2, i].imshow(img_np)
        hm = axes[2, i].imshow(heat, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        axes[2, i].axis("off")
    # colorbar
    fig.colorbar(hm, ax=axes.ravel().tolist().copy(), shrink=0.3, label="Attn")
    fig.suptitle(f"Epoch {epoch} — Attention Visualization (MIMIC val)", fontsize=9)
    path = save_dir / f"attention_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] info  attention Info: {path.name}")


# Implementation note.
best_metrics = {"acc": 0.0, "auc": 0.0, "loss": float("info ")}
history = {k: [] for k in [
    "train_loss", "train_acc", "val_loss", "val_acc", "val_auc",
    "val_auc_chf", "val_auc_normal", "val_auc_pneumonia", "lr",
]}

log.info(f"info {N_EPOCHS} epochs")
t0 = time.time()

for epoch in range(1, N_EPOCHS + 1):
    lr = optimizer.param_groups[0]["lr"]
    log.info(f"\n{'=' * 60}\nEpoch {epoch}/{N_EPOCHS}  lr={lr:.2e}")

    # ── Train ──────────────────────────────────────────────────
    train_loss, train_acc = train_one_epoch(
        mimic_train_loader, model, criterion, optimizer, device, epoch
)
    scheduler.step()
    log.info(f"  Train  loss={train_loss:.4f}  acc={train_acc:.4f}")

    # ── Validate ───────────────────────────────────────────────
    val_loss, val_acc, val_auc, val_auc_list = validate(
        mimic_test_loader, model, criterion, device, phase="Val"
)
    log.info(
        f"  Val    loss={val_loss:.4f}  acc={val_acc:.4f}  AUC={val_auc:.4f}"
        f"  (CHF={val_auc_list[0]:.3f} Normal={val_auc_list[1]:.3f} Pna={val_auc_list[2]:.3f})"
)

    # ── TensorBoard ────────────────────────────────────────────
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Acc/train", train_acc, epoch)
    writer.add_scalar("Acc/val", val_acc, epoch)
    writer.add_scalar("AUC/val", val_auc, epoch)
    writer.add_scalar("LR", lr, epoch)
    writer.add_scalar("AUC/CHF", val_auc_list[0], epoch)
    writer.add_scalar("AUC/Normal", val_auc_list[1], epoch)
    writer.add_scalar("AUC/Pneumonia", val_auc_list[2], epoch)

    # Implementation note.
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["val_auc"].append(val_auc)
    history["val_auc_chf"].append(val_auc_list[0])
    history["val_auc_normal"].append(val_auc_list[1])
    history["val_auc_pneumonia"].append(val_auc_list[2])
    history["lr"].append(lr)

    # Implementation note.
    def _save_best(tag, cond):
        ckpt_path = save_dir / f"best_{tag}.pth"
        state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save(state, ckpt_path)
        log.info(f"  ★ info  best_{tag}.pth (epoch={epoch})")

    if SAVE_BEST_BY == "acc":
        if val_acc >= max(best_metrics["acc"], 0):
            _save_best("acc", True)
            best_metrics["acc"] = val_acc
        if val_loss <= min(best_metrics["loss"], float("info ")):
            _save_best("loss", True)
            best_metrics["loss"] = val_loss
        if val_auc >= max(best_metrics["auc"], 0):
            _save_best("auc", True)
            best_metrics["auc"] = val_auc
    elif SAVE_BEST_BY == "auc":
        if val_auc >= max(best_metrics["auc"], 0):
            _save_best("auc", True)
            best_metrics["auc"] = val_auc
            best_metrics["acc"] = val_acc
            best_metrics["loss"] = val_loss
    else:  # loss
        if val_loss <= min(best_metrics["loss"], float("info ")):
            _save_best("loss", True)
            best_metrics["loss"] = val_loss
            best_metrics["acc"] = val_acc
            best_metrics["auc"] = val_auc

    # Attention-flow handling.
    if epoch % VIZ_FREQ == 0 or epoch == N_EPOCHS:
        save_attention_grid(model, mimic_test_loader, device, epoch, save_dir, VIZ_NUM_SAMPLES)

    elapsed = time.time() - t0
    log.info(f"  info {elapsed / 60:.1f} min  info {elapsed / epoch * (N_EPOCHS - epoch) / 60:.1f} min")

# Implementation note.
torch.save(model.state_dict(), save_dir / "final.pth")
log.info("\ndone!")

# Implementation note.
import matplotlib.pyplot as plt
epochs = np.arange(1, N_EPOCHS + 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(epochs, history["train_loss"], label="Train")
axes[0].plot(epochs, history["val_loss"], label="Val")
axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid()

axes[1].plot(epochs, history["train_acc"], label="Train")
axes[1].plot(epochs, history["val_acc"], label="Val")
axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid()

axes[2].plot(epochs, history["val_auc"], label="Val AUC", color="purple")
axes[2].plot(epochs, history["val_auc_chf"], label="CHF", linestyle="--", alpha=0.7)
axes[2].plot(epochs, history["val_auc_normal"], label="Normal", linestyle="--", alpha=0.7)
axes[2].plot(epochs, history["val_auc_pneumonia"], label="Pneumonia", linestyle="--", alpha=0.7)
axes[2].set_title("AUC"); axes[2].set_xlabel("Epoch"); axes[2].legend(fontsize=7); axes[2].grid()

fig.suptitle(f"Phase 2: Student ({BACKBONE}) on MIMIC", fontsize=11)
fig.savefig(save_dir / "training_curves.png", dpi=150, bbox_inches="tight")
log.info(f"Info: {save_dir / 'training_curves.png'}")

# Implementation note.
log.info("\n" + "=" * 60)
log.info("Info:")
log.info(f"  Best Val Acc:  {best_metrics['acc']:.4f}")
log.info(f"  Best Val Loss: {best_metrics['loss']:.4f}")
log.info(f"  Best Val AUC:  {best_metrics['auc']:.4f}")
log.info("=" * 60)

writer.close()
print(f"\n✅ info ！info {save_dir}")
print(f"   info  tensorboard --logdir={save_dir} info ")
