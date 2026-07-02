"""
Phase 4: Topology-Aware Collaborative Region Distillation
=========================================================
核心创新：蒸馏对象从原始注意力图 A 升级为拓扑感知注意力流 A^flow，
并采用"协同解耦"（Collaborative Region-Aware Distillation）策略。

问题（旧：硬解耦）：
    三块区域被完全割裂，各自蒸馏 → 判别信息断裂，区域间无信息流，AUC/F1 下降。

解决（新：协同解耦）：
    1. 三分区域（保留）：Core / Context / Background
    2. 跨区域交互：分离后让三块区域互相"沟通"，恢复全局一致性
    3. 全局 + 局部联合蒸馏：整体对齐 + 三区域分别对齐，防止区域跑偏
    4. 选择熵正则：仅作用于 Background，抑制噪声但不伤害核心判别

训练目标：
    L_total = L_task + λ_T_reg*L_T_reg + λ_mask*L_mask
            + λ_KL_global*L_KL_global + λ_KL_local*L_KL_local
            + λ_entropy*L_entropy_bg

对比实验：
    - Exp A（无 topology）：直接蒸馏 A_S → A_T
    - Exp B（有 topology，无协同）：蒸馏 A_S^flow → A_T^flow + 硬解耦
    - Exp C（有 topology + 协同）：蒸馏 A_S^flow → A_T^flow + 协同解耦（本次）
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
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tocard.config import (
    DATA_DIR, OUTPUT_DIR, BATCH_SIZE, NUM_WORKERS, N_EPOCHS,
    INIT_LR, WEIGHT_DECAY, USE_WEIGHTED_LOSS,
    BACKBONE, NUM_CLASSES, FREEZE_BACKBONE,
    AUG_ROTATION, AUG_CROP_SCALE, AUG_HFLIP,
    EVAL_TRAIN, SAVE_BEST_BY,
    VIZ_NUM_SAMPLES, VIZ_FREQ,
    SEED, DEVICE,
    TEACHER_WEIGHTS, STUDENT_WEIGHTS, DISTILL_PEAK, DISTILL_FINAL, DISTILL_WARMUP, DISTILL_TEMP, DISTILL_LR, DISTILL_PATIENCE, MIMIC_REPORTS_FILE,
    DISTILL_TEACHER, USE_PRETRAINED_BACKBONE,
)
from tocard.data.data_prep import build_mimic_loaders, compute_class_weights_for_loss
from tocard.models.student_model import StudentModel
from tocard.models.teacher_model import TeacherModel
from tocard.losses.attention_distillation_loss import DistillationLoss
from tocard.models.region_predictor import (
    RegionalDistillationLoss,
    generate_pseudo_labels,
    apply_region_masks,
)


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

# ── 模式选择 ─────────────────────────────────────────────────────────────────
USE_TOPOLOGY = True   # True → 蒸馏 A^flow，False → 蒸馏 A（Phase 3 对比基线）
# ── Stage 3 区域分解配置 ───────────────────────────────────────────────────
USE_REGIONAL = True   # True → 开启三分区域蒸馏
USE_ADAPTIVE_GATING = True   # True → 开启 Stage 4 动态权重门控（默认 True，设为 False 可退化回 Stage 3）
TAU_HIGH = 0.6        # 核心区域上阈值
TAU_LOW  = 0.1        # 背景区域下阈值
# 三个 λ 权重（均支持外部配置）
LAMBDA_T_REGION = 0.5  # λ_{T_reg}: Teacher 自监督伪标签损失权重
LAMBDA_MASK      = 1.0  # λ_{mask}: Dice mask 形状对齐权重
LAMBDA_KL_REGION = 0.5  # λ_{KL_local}: 局部区域 KL 权重
LAMBDA_KL_GLOBAL = 0.05 # 从 0.5 降到 0.05（Phase3 已对齐，KL≈0 无意义重复）
LAMBDA_ENTROPY   = 0.1  # α 熵正则（train loop 中，用于判别性）
LAMBDA_SPATIAL_ENTROPY = 1.0  # 背景空间熵（RegionalDistillationLoss 中，attention map 熵）
LAMBDA_NEG_CLS  = 0.0   # λ_{neg}: 负类约束权重（关闭）
# 区域权重：Core > Ctx > Background，防止 background 干扰
WEIGHT_CORE = 1.0
WEIGHT_CTX  = 0.7
WEIGHT_BG   = 0.3
DISTILL_WEIGHT_PEAK = DISTILL_PEAK
DISTILL_WEIGHT_FINAL = DISTILL_FINAL
DISTILL_WARMUP = DISTILL_WARMUP
FLOW_STEPS = 3

# ── 输出目录 ─────────────────────────────────────────────────────────────────
save_dir = Path(OUTPUT_DIR).parent / f"phase4_topology_flow{'__with' if USE_TOPOLOGY else '__no'}"
save_dir.mkdir(parents=True, exist_ok=True)
writer = SummaryWriter(save_dir)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(save_dir / "train_topology_flow.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)
log.info(f"=== Phase 4 Topology Flow 训练 ===")
log.info(f"  USE_TOPOLOGY = {USE_TOPOLOGY}")
log.info(f"  蒸馏目标: {'A_S^flow -> A_T^flow' if USE_TOPOLOGY else 'A_S -> A_T (baseline)'}")

# ── 数据 ─────────────────────────────────────────────────────────────────────
log.info("加载 MIMIC 数据集（use_text=True 以便 Teacher 接收报告）...")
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
    log.info(f"类别权重: {cls_weights.cpu().tolist()}")
else:
    cls_weights = None

# ── Teacher（冻结）────────────────────────────────────────────────────────────
log.info(f"构建 Teacher: backbone={BACKBONE}, num_classes={NUM_CLASSES}")
teacher = TeacherModel(
    backbone=BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=True,
    freeze_backbone=True,
    freeze_modulator=True,
    gaze_size=56,
).to(device)

if TEACHER_WEIGHTS and os.path.exists(TEACHER_WEIGHTS):
    state = torch.load(TEACHER_WEIGHTS, map_location=device, weights_only=True)
    teacher.load_state_dict(state, strict=False)
    log.info(f"  从 {TEACHER_WEIGHTS} 加载 Teacher 预训练权重")
else:
    log.warning(f"  未找到 Teacher 预训练权重 ({TEACHER_WEIGHTS})")

teacher.freeze_all()
teacher.eval()

t_info = teacher.describe()
log.info(f"  Teacher 总参数: {t_info['total_params']:,}  可训练: {t_info['trainable_params']:,}")
log.info(f"  Teacher topology_flow 参数: {t_info['topology_flow_params']:,}")

# ── 解冻 Teacher 的 region_predictor（已注释：完全冻结 Teacher，符合经典蒸馏范式）──
# if USE_REGIONAL:
#     teacher.unfreeze_region_predictor()
#     log.info(f"  Teacher region_predictor 参数: {t_info['region_predictor_params']:,}")

# ── Student（可训练）──────────────────────────────────────────────────────────
log.info(f"构建 Student: backbone={BACKBONE}, num_classes={NUM_CLASSES}")
student = StudentModel(
    backbone=BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=True,
    freeze_backbone=FREEZE_BACKBONE,
).to(device)

s_info = student.describe()
log.info(f"  Student 总参数: {s_info['total_params']:,}  可训练: {s_info['trainable_params']:,}")
log.info(f"  Student topology_flow 参数: {s_info['topology_flow_params']:,}")

# ── 自动检测 distill 输出的学生模型 ──────────────────────────────────────────
# 优先使用 train_distillation.py 输出的最佳模型
_distill_teacher_tag = f"teacher_{DISTILL_TEACHER}"
_distill_student_tag = "scratch" if not USE_PRETRAINED_BACKBONE else "pretrained"
_distill_save_dir = Path(OUTPUT_DIR).parent / "phase3_distillation" / _distill_teacher_tag / _distill_student_tag
_auto_distill_weights = _distill_save_dir / "distilled_best_model.pth"

if _auto_distill_weights.exists():
    STUDENT_WEIGHTS = str(_auto_distill_weights)
    print(f"[INFO] 检测到 distill 输出的学生模型: {STUDENT_WEIGHTS}")

# ── 加载 Student 预训练权重 ──────────────────────────────────────────────────
if STUDENT_WEIGHTS and os.path.exists(STUDENT_WEIGHTS):
    stu_state = torch.load(STUDENT_WEIGHTS, map_location=device, weights_only=True)
    student.load_state_dict(stu_state, strict=False)
    log.info(f"  [*] 已加载 Student 预训练权重: {STUDENT_WEIGHTS}")
else:
    log.warning(f"  未找到 Student 预训练权重 ({STUDENT_WEIGHTS})")

# ── 关键修复：checkpoint 中所有 requires_grad=False，
#    load_state_dict 会覆盖匹配参数的梯度标志，
#    这里统一按 FREEZE_BACKBONE 重新设置梯度开关 ─────────────────────────────
for param in student.parameters():
    param.requires_grad = not FREEZE_BACKBONE
log.info(f"  Student 参数梯度: backbone={'冻结' if FREEZE_BACKBONE else '可训练'}, 其余模块=可训练")

# ── 组合损失 ─────────────────────────────────────────────────────────────────
if USE_REGIONAL:
    criterion = RegionalDistillationLoss(
        task_weight=1.0,
        lambda_T_region=LAMBDA_T_REGION,
        lambda_mask=LAMBDA_MASK,
        lambda_KL_region=LAMBDA_KL_REGION,
        lambda_KL_global=LAMBDA_KL_GLOBAL,
        lambda_entropy=LAMBDA_SPATIAL_ENTROPY,  # attention 空间熵权重
        weight_core=WEIGHT_CORE,
        weight_ctx=WEIGHT_CTX,
        weight_bg=WEIGHT_BG,
        tau_high=TAU_HIGH,
        tau_low=TAU_LOW,
        temperature=DISTILL_TEMP,
        class_weights=cls_weights,
        distill_weight_peak=DISTILL_WEIGHT_PEAK,
        distill_weight_final=DISTILL_WEIGHT_FINAL,
        distill_warmup_epochs=DISTILL_WARMUP,
        total_epochs=N_EPOCHS,
    )
    log.info(f"[Stage 3→4] 协同区域蒸馏已启用")
    log.info(f"  λ_T_reg={LAMBDA_T_REGION}  λ_mask={LAMBDA_MASK}  λ_KL_local={LAMBDA_KL_REGION}  λ_KL_global={LAMBDA_KL_GLOBAL}  λ_entropy(α)={LAMBDA_ENTROPY}  λ_entropy(attn)={LAMBDA_SPATIAL_ENTROPY}")
    log.info(f"  区域权重: Core={WEIGHT_CORE}  Ctx={WEIGHT_CTX}  Bg={WEIGHT_BG}")
    log.info(f"  阈值: τ_high={TAU_HIGH}  τ_low={TAU_LOW}")
else:
    criterion = DistillationLoss(
        task_weight=1.0,
        distill_weight=DISTILL_PEAK,
        temperature=DISTILL_TEMP,
        class_weights=cls_weights,
    )
criterion = criterion.to(device)

# ── 优化器 ───────────────────────────────────────────────────────────────────
LR = DISTILL_LR
# 仅优化 Student（包含 AdaptiveGating），Teacher 完全冻结（经典蒸馏范式）
trainable_params = list(student.parameters())
log.info(f"优化器包含: Student (含 gating) (共 {sum(p.numel() for p in trainable_params):,} 参数)")
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, trainable_params),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)
log.info(f"优化器: AdamW(lr={LR}, wd={WEIGHT_DECAY}), scheduler: CosineAnnealing(T_max={N_EPOCHS})")

# ── 多卡支持 ─────────────────────────────────────────────────────────────────
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    teacher = nn.DataParallel(teacher)
    student = nn.DataParallel(student)
    log.info(f"  已启用 DataParallel，共 {torch.cuda.device_count()} GPU")
else:
    log.info(f"  单卡模式，跳过 DataParallel")

# ── 辅助函数 ─────────────────────────────────────────────────────────────────
def compute_metrics(gt_labels, pd_probs):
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


# ── 单 epoch 训练（Stage 3 区域分解版）───────────────────────────────────────
def train_one_epoch(loader, teacher, student, criterion, optimizer, device, epoch, use_flow=True):
    teacher.eval()
    student.train()
    total_loss, total_loss_task = 0.0, 0.0
    total_loss_dist = 0.0
    total_loss_T_reg = 0.0
    total_loss_mask = 0.0
    total_loss_KL_region = 0.0
    total_correct, total_count = 0, 0
    # Stage 4 动态权重累加器
    total_alpha_core = 0.0
    total_alpha_ctx  = 0.0
    total_alpha_bg  = 0.0
    total_alpha_entropy = 0.0
    total_L_bg_sup = 0.0
    total_L_KL_global = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for batch_idx, (imgs, labels, gaze, texts) in enumerate(pbar):
        imgs = imgs.to(device)
        labels = labels.to(device)
        gaze = gaze.to(device)
        texts = list(texts)

        # ── Flow Warmup：前 N 轮禁用 Flow，先建立判别结构 ───────────────
        use_flow = epoch > FLOW_WARMUP

        # ── Teacher 前向 ───────────────────────────────────────────────
        # Stage3：禁止整段包在 no_grad 里，否则 masks_T 无计算图，Teacher region_predictor 永远学不到
        try:
            if USE_REGIONAL:
                teacher_out = teacher(imgs, texts, gaze, return_regions=True, use_flow=use_flow)
                attn_teacher = teacher_out["attn_flow"]
                masks_T = teacher_out["masks"]
                A_T_core = teacher_out["A_core"]
                A_T_ctx  = teacher_out["A_ctx"]
                A_T_bg   = teacher_out["A_bg"]
            else:
                with torch.no_grad():
                    _, attn_teacher = teacher(imgs, texts, gaze, return_attn=True)
        except RuntimeError as e:
            if "cuda" in str(e).lower() or "illegal" in str(e).lower():
                log.error(f"  [CUDA Error batch {batch_idx}] imgs={imgs.shape} gaze={gaze.shape} texts={len(texts)}")
                log.error(f"  CUDA错误: {e}")
                torch.cuda.empty_cache()
                continue
            raise

        # ── Student 前向 ───────────────────────────────────────────────
        try:
            if USE_REGIONAL:
                student_out = student(imgs, return_regions=True, use_flow=use_flow)
                logits_student = student_out["logits"]
                attn_student = student_out["attn_flow"]
                masks_S = student_out["masks"]
                A_S_core = student_out["A_core"]
                A_S_ctx  = student_out["A_ctx"]
                A_S_bg   = student_out["A_bg"]
                alpha    = student_out.get("alpha", None)   # Stage 4 动态权重
            else:
                logits_student, attn_student = student(imgs, return_attn=True)
                alpha = None
        except RuntimeError as e:
            if "cuda" in str(e).lower() or "illegal" in str(e).lower():
                log.error(f"  [CUDA Error batch {batch_idx}] imgs={imgs.shape}")
                log.error(f"  CUDA错误: {e}")
                torch.cuda.empty_cache()
                continue
            raise

        # ── 区域蒸馏损失 ──────────────────────────────────────────────
        if USE_REGIONAL:
            pseudo_labels = generate_pseudo_labels(
                attn_teacher, tau_high=TAU_HIGH, tau_low=TAU_LOW
            )
            loss_dict = criterion(
                logits_student=logits_student,
                y_true=labels,
                attn_T=attn_teacher,   # 全局注意力流（用于 Global KL）
                attn_S=attn_student,
                masks_T=masks_T,
                masks_S=masks_S,
                A_T_core=A_T_core, A_T_ctx=A_T_ctx, A_T_bg=A_T_bg,
                A_S_core=A_S_core, A_S_ctx=A_S_ctx, A_S_bg=A_S_bg,
                pseudo_labels=pseudo_labels,
                masks_T_logits=teacher_out["mask_logits"],
                alpha=alpha if USE_ADAPTIVE_GATING else None,
            )
        else:
            loss_dict = criterion(logits_student, labels, attn_student, attn_teacher)

        loss = loss_dict["total"]

        # ── 负类约束 Loss（降低假阳性，margin 版本）────────────────────
        # 仅对负类（非真实类别）计算约束，加入 margin 保护安全预测
        n_cls = logits_student.shape[1]
        pred_probs = torch.sigmoid(logits_student.float())
        neg_mask = (1 - F.one_hot(labels, num_classes=n_cls)).float()
        neg_pred = pred_probs * neg_mask
        margin = 0.0
        neg_pred = torch.relu(neg_pred - margin)
        L_neg = (neg_pred ** 2).sum() / (neg_mask.sum() + 1e-6)
        loss = loss + LAMBDA_NEG_CLS * L_neg

        optimizer.zero_grad()

        # ── Step 2 & 3: α 熵正则化（防止权重极化塌缩）─────────────────────
        loss_alpha_entropy = 0.0
        if USE_REGIONAL and USE_ADAPTIVE_GATING and alpha is not None:
            alpha_entropy = torch.mean(torch.sum(alpha * torch.log(alpha + 1e-8), dim=1))
            loss_alpha_entropy = LAMBDA_ENTROPY * alpha_entropy
            loss = loss + loss_alpha_entropy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()

        pred = logits_student.argmax(dim=1)
        total_correct += (pred == labels).sum().item()
        total_count += labels.size(0)
        total_loss      += loss_dict["total"].item() * labels.size(0)
        total_loss_task += loss_dict["task"].item() * labels.size(0)
        if USE_REGIONAL:
            total_loss_T_reg     += loss_dict["L_T_region"].item() * labels.size(0)
            total_loss_mask      += loss_dict["L_mask"].item() * labels.size(0)
            total_loss_KL_region += loss_dict["L_KL_region"].item() * labels.size(0)
            total_L_KL_global   += loss_dict["L_KL_global"].item() * labels.size(0)
            total_L_bg_sup      += loss_dict["L_bg_sup"].item() * labels.size(0)
            total_loss_dist      += (loss_dict["L_T_region"].item() + loss_dict["L_mask"].item() + loss_dict["L_KL_region"].item()) * labels.size(0)
        else:
            total_loss_dist += loss_dict["distill"].item() * labels.size(0)

        # Stage 4 动态权重监控
        if USE_REGIONAL and USE_ADAPTIVE_GATING:
            total_alpha_core += loss_dict["alpha_core"] * labels.size(0)
            total_alpha_ctx  += loss_dict["alpha_ctx"]  * labels.size(0)
            total_alpha_bg   += loss_dict["alpha_bg"]   * labels.size(0)
            total_alpha_entropy += loss_alpha_entropy * labels.size(0)
            pbar.set_postfix(
                loss=loss.item(), task=loss_dict["task"].item(),
                dist=loss_dict.get("L_KL_region", loss_dict.get("distill", 0.0)).item(),
                α_c=loss_dict["alpha_core"], α_x=loss_dict["alpha_ctx"], α_b=loss_dict["alpha_bg"]
            )
        else:
            pbar.set_postfix(loss=loss.item(), task=loss_dict["task"].item(),
                             dist=loss_dict.get("L_KL_region", loss_dict.get("distill", 0.0)).item())

    result = {
        "loss": total_loss / total_count,
        "task": total_loss_task / total_count,
        "distill": total_loss_dist / total_count,
        "acc": total_correct / total_count,
    }
    if USE_REGIONAL:
        result["L_T_region"]  = total_loss_T_reg / total_count
        result["L_mask"]     = total_loss_mask / total_count
        result["L_KL_region"] = total_loss_KL_region / total_count
        result["L_KL_global"] = total_L_KL_global / total_count
        result["L_bg_sup"]    = total_L_bg_sup / total_count
        # Stage 4: 动态权重均值
        if USE_ADAPTIVE_GATING:
            result["alpha_core"] = total_alpha_core / total_count
            result["alpha_ctx"]  = total_alpha_ctx  / total_count
            result["alpha_bg"]   = total_alpha_bg   / total_count
            result["alpha_entropy"] = total_alpha_entropy / total_count
    return result

# ── 验证（Stage 3 区域分解版）──────────────────────────────────────────────
@torch.no_grad()
def validate(loader, teacher, student, criterion, device, phase="Val"):
    teacher.eval()
    student.eval()
    all_labels, all_probs = [], []
    total_loss, total_loss_task = 0.0, 0.0
    total_loss_dist = 0.0
    total_loss_T_reg = 0.0
    total_loss_mask = 0.0
    total_loss_KL_region = 0.0
    total_correct, total_count = 0, 0

    pbar = tqdm(loader, desc=f"{phase}", leave=False)
    for imgs, labels, gaze, texts in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        gaze = gaze.to(device)
        texts = list(texts)

        try:
            with torch.no_grad():
                if USE_REGIONAL:
                    teacher_out = teacher(imgs, texts, gaze, return_regions=True)
                    attn_teacher = teacher_out["attn_flow"]
                    masks_T = teacher_out["masks"]
                    A_T_core = teacher_out["A_core"]
                    A_T_ctx  = teacher_out["A_ctx"]
                    A_T_bg   = teacher_out["A_bg"]
                    student_out = student(imgs, return_regions=True)
                    logits_student = student_out["logits"]
                    attn_student = student_out["attn_flow"]
                    masks_S = student_out["masks"]
                    A_S_core = student_out["A_core"]
                    A_S_ctx  = student_out["A_ctx"]
                    A_S_bg   = student_out["A_bg"]
                    pseudo_labels = generate_pseudo_labels(attn_teacher, tau_high=TAU_HIGH, tau_low=TAU_LOW)
                    loss_dict = criterion(
                        logits_student=logits_student, y_true=labels,
                        attn_T=attn_teacher,
                        attn_S=attn_student,
                        masks_T=masks_T, masks_S=masks_S,
                        A_T_core=A_T_core, A_T_ctx=A_T_ctx, A_T_bg=A_T_bg,
                        A_S_core=A_S_core, A_S_ctx=A_S_ctx, A_S_bg=A_S_bg,
                        pseudo_labels=pseudo_labels,
                        masks_T_logits=teacher_out["mask_logits"],
                    )
                else:
                    _, attn_teacher = teacher(imgs, texts, gaze, return_attn=True)
                    logits_student, attn_student = student(imgs, return_attn=True)
                    loss_dict = criterion(logits_student, labels, attn_student, attn_teacher)
        except RuntimeError as e:
            if "cuda" in str(e).lower() or "illegal" in str(e).lower():
                log.error(f"  [CUDA Error Val batch] imgs={imgs.shape}")
                log.error(f"  CUDA错误: {e}")
                torch.cuda.empty_cache()
                continue
            raise

        probs = torch.softmax(logits_student, dim=1)
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        total_correct += (logits_student.argmax(1) == labels).sum().item()
        total_count += labels.size(0)
        total_loss      += loss_dict["total"].item() * labels.size(0)
        total_loss_task += loss_dict["task"].item() * labels.size(0)
        if USE_REGIONAL:
            total_loss_dist += (loss_dict["L_T_region"].item() + loss_dict["L_mask"].item() + loss_dict["L_KL_region"].item()) * labels.size(0)
            total_loss_T_reg += loss_dict["L_T_region"].item() * labels.size(0)
            total_loss_mask  += loss_dict["L_mask"].item() * labels.size(0)
            total_loss_KL_region += loss_dict["L_KL_region"].item() * labels.size(0)
        else:
            total_loss_dist += loss_dict["distill"].item() * labels.size(0)
        pbar.set_postfix(loss=total_loss / total_count, acc=total_correct / total_count)

    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    acc, auc_macro, auc_list = compute_metrics(all_labels, all_probs)

    result = {
        "loss": total_loss / total_count,
        "task": total_loss_task / total_count,
        "distill": total_loss_dist / total_count,
        "acc": acc,
        "auc": auc_macro,
        "auc_per_class": auc_list,
    }
    if USE_REGIONAL:
        result["L_T_region"]  = total_loss_T_reg / total_count
        result["L_mask"]     = total_loss_mask / total_count
        result["L_KL_region"] = total_loss_KL_region / total_count
    return result



# ── 注意力可视化 ──────────────────────────────────────────────────────────────
def save_attention_comparison(
    teacher, student, loader, device, epoch, save_dir,
    num_samples=8, use_topology=True
):
    """
    核心可视化：原始注意力 vs 拓扑流注意力，Teacher vs Student。
    无 topology 模式：每行 [原图 | Teacher A_T | Student A_S]
    有 topology 模式：每行 [原图 | Teacher A_T^flow | Student A_S^flow]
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

    suffix = "flow" if use_topology else "raw"
    label_names = ["CHF", "Normal", "Pneumonia"]

    fig, axes = plt.subplots(3, n, figsize=(n * 1.4, 5), squeeze=False)

    for i in range(n):
        img_disp = imgs_np[i].transpose(1, 2, 0)
        img_disp = img_disp * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_disp = np.clip(img_disp, 0, 1)

        axes[0, i].imshow(img_disp)
        axes[0, i].set_title(f"GT: {label_names[labels[i]]}", fontsize=7)
        axes[0, i].axis("off")

        t_label = f"Teacher A_T^flow" if use_topology else f"Teacher A_T"
        s_label = f"Student A_S^flow" if use_topology else f"Student A_S"

        axes[1, i].imshow(attn_t[i, 0].numpy(), cmap="jet", vmin=0, vmax=1)
        axes[1, i].set_title(t_label, fontsize=7)
        axes[1, i].axis("off")

        axes[2, i].imshow(attn_s[i, 0].numpy(), cmap="jet", vmin=0, vmax=1)
        axes[2, i].set_title(s_label, fontsize=7)
        axes[2, i].axis("off")

    topo_str = "Topology Flow" if use_topology else "No Topology (Baseline)"
    fig.suptitle(f"Epoch {epoch} — {topo_str}", fontsize=9)
    path = save_dir / f"attn_comparison_{suffix}_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] 保存 attention 对比: {path.name}")


def save_flow_analysis(
    teacher, student, loader, device, epoch, save_dir, num_samples=5
):
    """
    6行深度对比（每列一个样本）：
        Row 0: 原图
        Row 1: Teacher A_T (raw, 流前)
        Row 2: Teacher A_T^flow (流后)
        Row 3: |A_T^flow - A_T| 差值热力图
        Row 4: Student A_S^flow
        Row 5: 归一化差值 (A_S^flow - A_T^flow) / (std + eps)

    log 中打印统计：均值/方差/峰值位置变化/diff幅度。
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
        # ── Teacher: 原始 A_T（从 modulator，不经 flow）─────────────
        feat_t = teacher.backbone(imgs[:n])
        text_feat_t = teacher.text_encoder.encode(texts[:n])
        gaze_input = gaze_viz[:n]
        if gaze_input.dim() == 3:
            gaze_input = gaze_input.unsqueeze(1)
        gaze_input = torch.nn.functional.interpolate(
            gaze_input, size=(teacher.map_size, teacher.map_size),
            mode="bilinear", align_corners=False)
        gaze_gating_t = teacher.gaze_encoder(gaze_input)
        attn_raw_t = teacher.attention_modulator(feat_t, gaze_gating_t, text_feat_t)
        # 三层拓扑流：local + semantic + anatomic
        attn_flow_t = teacher.topology_flow(attn_raw_t, feat_t)

        # ── Student: A_S^flow ──────────────────────────────────────
        feat_s = student.backbone(imgs[:n])
        attn_raw_s = student.attention_head(feat_s)
        # 三层拓扑流
        attn_flow_s = student.topology_flow(attn_raw_s, feat_s)

    attn_raw_np  = attn_raw_t.cpu().numpy()
    attn_flow_t_np = attn_flow_t.cpu().numpy()
    attn_flow_s_np = attn_flow_s.cpu().numpy()
    imgs_np = imgs[:n].cpu().numpy()
    imgs_np = imgs[:n].cpu().numpy()
    label_names = ["CHF", "Normal", "Pneumonia"]

    # ── 统计（打印到 log）──────────────────────────────────────────
    def _stats(arr):
        return f"mean={arr.mean():.4f} std={arr.std():.4f} max={arr.max():.4f}"

    diff_t = np.abs(attn_flow_t_np - attn_raw_np)
    log.info(
        f"  [Flow-Stats] T_raw [{_stats(attn_raw_np)}]  "
        f"T_flow [{_stats(attn_flow_t_np)}]  "
        f"|T_flow-raw| [{_stats(diff_t)}]"
    )

    # ── 6行布局 ───────────────────────────────────────────────────
    fig, axes = plt.subplots(6, n, figsize=(n * 1.4, 10), squeeze=False)

    for i in range(n):
        img_disp = imgs_np[i].transpose(1, 2, 0)
        img_disp = img_disp * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_disp = np.clip(img_disp, 0, 1)

        axes[0, i].imshow(img_disp)
        axes[0, i].set_title(f"GT: {label_names[labels[i]]}", fontsize=7)
        axes[0, i].axis("off")

        axes[1, i].imshow(attn_raw_np[i, 0], cmap="jet", vmin=0, vmax=1)
        axes[1, i].set_title("Teacher A_T (raw)", fontsize=6)
        axes[1, i].axis("off")

        axes[2, i].imshow(attn_flow_t_np[i, 0], cmap="jet", vmin=0, vmax=1)
        axes[2, i].set_title("Teacher A_T^flow", fontsize=6)
        axes[2, i].axis("off")

        axes[3, i].imshow(diff_t[i, 0], cmap="hot", vmin=0, vmax=diff_t.max())
        axes[3, i].set_title(f"|T_flow-raw| max={diff_t[i,0].max():.2f}", fontsize=5)
        axes[3, i].axis("off")

        axes[4, i].imshow(attn_flow_s_np[i, 0], cmap="jet", vmin=0, vmax=1)
        axes[4, i].set_title("Student A_S^flow", fontsize=6)
        axes[4, i].axis("off")

        # T-S 归一化差值
        ts_diff = attn_flow_s_np[i, 0] - attn_flow_t_np[i, 0]
        ts_diff = ts_diff / (ts_diff.std() + 1e-6)
        vmax = max(abs(ts_diff.min()), abs(ts_diff.max()))
        axes[5, i].imshow(ts_diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[5, i].set_title(f"T-S diff norm={np.abs(ts_diff).mean():.2f}", fontsize=5)
        axes[5, i].axis("off")

    fig.suptitle(
        f"Epoch {epoch} — Flow Analysis (T-S diff: blue=T higher, red=S higher)",
        fontsize=9,
    )
    path = save_dir / f"flow_analysis_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] 保存 flow 分析: {path.name}")


def save_regional_analysis(
    teacher, student, loader, device, epoch, save_dir, num_samples=5
):
    """
    Stage 3 区域分解可视化（6行 x n列）：
        Row 0: 原图
        Row 1: Teacher A_T^flow（纯热力图）
        Row 2: 胸片灰度底图 + Teacher A_T^flow（jet 上采样后半透明叠加，与常见 CAM/图2 一致）
        Row 3: |T_core - S_core| 差值
        Row 4: Student A_S^flow
        Row 5: 同上，Student 叠加
    """
    import matplotlib.pyplot as plt

    teacher.eval()
    student.eval()

    imgs, labels, gaze, texts = next(iter(loader))
    imgs = imgs.to(device)
    gaze_v = gaze.to(device)
    texts = list(texts)
    n = min(num_samples, imgs.size(0))

    with torch.no_grad():
        teacher_out = teacher(imgs[:n], texts[:n], gaze_v[:n], return_regions=True)
        student_out = student(imgs[:n], return_regions=True)

    attn_t  = teacher_out["attn_flow"].cpu().numpy()[:n]
    masks_t = teacher_out["masks"].cpu().numpy()[:n]   # [n, 3, 7, 7]
    attn_s  = student_out["attn_flow"].cpu().numpy()[:n]
    masks_s = student_out["masks"].cpu().numpy()[:n]
    imgs_np = imgs[:n].cpu().numpy()
    label_names = ["CHF", "Normal", "Pneumonia"]

    fig, axes = plt.subplots(6, n, figsize=(n * 1.4, 10), squeeze=False)

    def _overlay_flow_on_cxr(img_rgb: np.ndarray, attn_hw: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """胸片反归一化 RGB [H,W,3] + 注意力 [h,w]，双线性上采样 jet 后与灰度胸片半透明融合。"""
        H, W = img_rgb.shape[0], img_rgb.shape[1]
        a = torch.from_numpy(np.asarray(attn_hw, dtype=np.float32))[None, None]
        a_up = torch.nn.functional.interpolate(
            a, size=(H, W), mode="bilinear", align_corners=False
        )[0, 0].numpy()
        a_up = np.clip(a_up, 0.0, 1.0)
        gray = (
            0.2989 * img_rgb[..., 0]
            + 0.5870 * img_rgb[..., 1]
            + 0.1140 * img_rgb[..., 2]
        )
        base = np.stack([gray, gray, gray], axis=-1)
        heat = plt.cm.jet(a_up)[..., :3]
        out = (1.0 - alpha) * base + alpha * heat
        return np.clip(out, 0.0, 1.0)

    for i in range(n):
        # Row 0: 原图
        img_disp = imgs_np[i].transpose(1, 2, 0)
        img_disp = img_disp * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_disp = np.clip(img_disp, 0, 1)
        axes[0, i].imshow(img_disp)
        axes[0, i].set_title(f"GT: {label_names[labels[i]]}", fontsize=6)
        axes[0, i].axis("off")

        # Row 1: Teacher A_T^flow
        axes[1, i].imshow(attn_t[i, 0], cmap="jet", vmin=0, vmax=1)
        axes[1, i].set_title("Teacher A_T^flow", fontsize=6)
        axes[1, i].axis("off")

        # Row 2: 胸片 + Teacher A_T^flow 叠加（图2 风格）
        blend_t = _overlay_flow_on_cxr(img_disp, attn_t[i, 0], alpha=0.5)
        axes[2, i].imshow(blend_t)
        mc, mx, mb = masks_t[i, 0].mean(), masks_t[i, 1].mean(), masks_t[i, 2].mean()
        axes[2, i].set_title(f"T: CXR+A^flow\nC={mc:.2f} X={mx:.2f} B={mb:.2f}", fontsize=4)
        axes[2, i].axis("off")

        # Row 3: |T_core - S_core|
        diff_core = np.abs(masks_t[i, 0] - masks_s[i, 0])
        axes[3, i].imshow(diff_core, cmap="hot", vmin=0, vmax=diff_core.max() + 1e-6)
        axes[3, i].set_title(f"|T-S core| max={diff_core.max():.2f}", fontsize=5)
        axes[3, i].axis("off")

        # Row 4: Student A_S^flow
        axes[4, i].imshow(attn_s[i, 0], cmap="jet", vmin=0, vmax=1)
        axes[4, i].set_title("Student A_S^flow", fontsize=6)
        axes[4, i].axis("off")

        # Row 5: 胸片 + Student A_S^flow 叠加
        blend_s = _overlay_flow_on_cxr(img_disp, attn_s[i, 0], alpha=0.5)
        axes[5, i].imshow(blend_s)
        sc, sx, sb = masks_s[i, 0].mean(), masks_s[i, 1].mean(), masks_s[i, 2].mean()
        axes[5, i].set_title(f"S: CXR+A^flow\nC={sc:.2f} X={sx:.2f} B={sb:.2f}", fontsize=4)
        axes[5, i].axis("off")

    fig.suptitle(f"Epoch {epoch} — Regional Distillation Analysis", fontsize=9)
    path = save_dir / f"regional_analysis_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] 保存区域分析: {path.name}")


# ── 保存最佳模型 ─────────────────────────────────────────────────────────────
def save_best(student, metrics, save_dir, prefix="topology"):
    auc_val = metrics["auc"]
    acc_val = metrics["acc"]
    loss_val = metrics["loss"]

    path = save_dir / f"{prefix}_best_model.pth"
    state = student.module.state_dict() if isinstance(student, nn.DataParallel) else student.state_dict()
    torch.save(state, path)
    log.info(f"  [Save] 保存最佳模型 (acc={acc_val:.4f}, auc={auc_val:.4f}, loss={loss_val:.4f}): {path.name}")
    return path


# ── 训练主循环 ─────────────────────────────────────────────────────────────
best_auc = 0.0
epochs_no_improve = 0
history = {k: [] for k in [
    "train_loss", "train_task", "train_distill", "train_acc",
    "val_loss", "val_task", "val_distill", "val_acc", "val_auc",
    "val_auc_chf", "val_auc_normal", "val_auc_pneumonia", "lr",
    "lambda_distill",
    "L_T_region", "L_mask", "L_KL_region",
]}

log.info(f"\n{'=' * 60}\n"
         f"开始 Topology Flow 蒸馏训练\n"
         f"  - epochs       = {N_EPOCHS}\n"
         f"  - USE_TOPOLOGY = {USE_TOPOLOGY}\n"
         f"  - distill_w    = cosine(0→{DISTILL_WEIGHT_PEAK}→{DISTILL_WEIGHT_FINAL}, warmup={DISTILL_WARMUP}ep)\n"
         f"  - temperature  = {DISTILL_TEMP}\n"
         f"  - lr          = {DISTILL_LR}\n"
         f"  - patience    = {DISTILL_PATIENCE} (early stopping)\n"
         f"{'=' * 60}")
t0 = time.time()

# ── Flow Warmup（前 N 轮禁用 Flow，避免破坏判别结构）────────────
FLOW_WARMUP = 0   # 前 0 轮不用 Topology Flow

for epoch in range(1, N_EPOCHS + 1):
    criterion.set_epoch(epoch)
    lr = optimizer.param_groups[0]["lr"]
    lw = criterion.distill_weight

    # ── Train ────────────────────────────────────────────────────────────────
    train_metrics = train_one_epoch(
        mimic_train_loader, teacher, student, criterion, optimizer, device, epoch
    )
    scheduler.step()

    stage3_str = ""
    alpha_str = ""
    if USE_REGIONAL:
        stage3_str = (
            f" [Collab] T_reg={train_metrics.get('L_T_region', 0):.4f}  "
            f"mask={train_metrics.get('L_mask', 0):.4f}  "
            f"KL_local={train_metrics.get('L_KL_region', 0):.4f}  "
            f"KL_global={train_metrics.get('L_KL_global', 0):.4f}  "
            f"L_bg_sup={train_metrics.get('L_bg_sup', 0):.4f}"
        )
        if USE_ADAPTIVE_GATING:
            alpha_str = (
                f"  α=[{train_metrics.get('alpha_core', 0):.3f},"
                f"{train_metrics.get('alpha_ctx', 0):.3f},"
                f"{train_metrics.get('alpha_bg', 0):.3f}]"
                f"  H(α)={train_metrics.get('alpha_entropy', 0):.4f}"
            )
    log.info(
        f"  Train  loss={train_metrics['loss']:.4f}  "
        f"task={train_metrics['task']:.4f}  "
        f"dist={train_metrics['distill']:.4f}  "
        f"acc={train_metrics['acc']:.4f}"
        f"{stage3_str}"
        f"{alpha_str}"
        f"  λ={lw:.2f}"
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
    writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
    writer.add_scalar("Loss/train_task", train_metrics["task"], epoch)
    writer.add_scalar("Loss/train_distill", train_metrics["distill"], epoch)
    writer.add_scalar("Acc/train", train_metrics["acc"], epoch)
    writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
    writer.add_scalar("Loss/val_task", val_metrics["task"], epoch)
    writer.add_scalar("Loss/val_distill", val_metrics["distill"], epoch)
    writer.add_scalar("Acc/val", val_metrics["acc"], epoch)
    writer.add_scalar("AUC/val", val_metrics["auc"], epoch)
    writer.add_scalar("AUC/val_chf", auc_list[0], epoch)
    writer.add_scalar("AUC/val_normal", auc_list[1], epoch)
    writer.add_scalar("AUC/val_pneumonia", auc_list[2], epoch)
    writer.add_scalar("LR", lr, epoch)
    writer.add_scalar("Lambda/distill", lw, epoch)
    # Stage 4 动态权重监控
    if USE_REGIONAL and USE_ADAPTIVE_GATING:
        writer.add_scalar("Alpha/core", train_metrics.get("alpha_core", 0), epoch)
        writer.add_scalar("Alpha/ctx",  train_metrics.get("alpha_ctx", 0), epoch)
        writer.add_scalar("Alpha/bg",   train_metrics.get("alpha_bg", 0), epoch)
        writer.add_scalar("Alpha/entropy", train_metrics.get("alpha_entropy", 0), epoch)

    # ── 可视化 ──────────────────────────────────────────────────────────────
    if epoch % VIZ_FREQ == 0:
        save_attention_comparison(
            teacher, student, mimic_test_loader, device, epoch, save_dir,
            num_samples=VIZ_NUM_SAMPLES, use_topology=USE_TOPOLOGY
        )
        save_flow_analysis(
            teacher, student, mimic_test_loader, device, epoch, save_dir,
            num_samples=VIZ_NUM_SAMPLES
        )
        if USE_REGIONAL:
            save_regional_analysis(
                teacher, student, mimic_test_loader, device, epoch, save_dir,
                num_samples=VIZ_NUM_SAMPLES
            )

    # ── 保存最佳模型 & Early Stopping ──────────────────────────────────────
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
    # ── 基本指标记录 ───────────────────────────────────────────────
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
        "lambda_distill": lw,
    }.items():
        history[k].append(v)

    # ── Stage 3 区域指标记录 ─────────────────────────────────────────
    if USE_REGIONAL:
        for k in ["L_T_region", "L_mask", "L_KL_region"]:
            history[k].append(train_metrics.get(k, 0.0))

    elapsed = time.time() - t0
    log.info(f"  [time] {elapsed:.0f}s ({elapsed / epoch:.1f}s/epoch)  best_auc={best_auc:.4f}")

# ── 结束时加载最佳 Student 模型 ─────────────────────────────────────────────
best_path = save_dir / "topology_best_model.pth"
if best_path.exists():
    log.info(f"\n加载最佳 Student: {best_path.name} (auc={best_auc:.4f})")
    state = torch.load(best_path, map_location=device)
    student.load_state_dict(state)

# ── 保存训练历史 ─────────────────────────────────────────────────────────────
import json
history_path = save_dir / "training_history.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
log.info(f"\n[DONE] Phase 4 Topology Flow 完成！best_auc={best_auc:.4f}，模型保存于 {save_dir}")

# ── 保存最终模型 ─────────────────────────────────────────────────────────────
final_path = save_dir / "topology_final_model.pth"
state = student.module.state_dict() if isinstance(student, nn.DataParallel) else student.state_dict()
torch.save(state, final_path)
log.info(f"  最终模型: {final_path.name}")
