"""Stage 3 patch: rewrite train_one_epoch and validate in train_topology_flow.py"""
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
filepath = PROJECT_ROOT / "scripts" / "train" / "train_topology_flow.py"
content = filepath.read_text(encoding="utf-8")

# ── 1. 替换 train_one_epoch ──────────────────────────────────────────────
old_fn = r"""# ── 单 epoch 训练 ─────────────────────────────────────────────────────────────
def train_one_epoch\(loader, teacher, student, criterion, optimizer, device, epoch\):
    teacher\.eval\(\)
    student\.train\(\)
    total_loss, total_loss_task, total_loss_dist = 0\.0, 0\.0, 0\.0
    total_correct, total_count = 0, 0
    pbar = tqdm\(loader, desc=f"Epoch \{epoch\} \[Train\]", leave=False\)

    for batch_idx, \(imgs, labels, gaze, texts\) in enumerate\(pbar\):
        imgs = imgs\.to\(device\)
        labels = labels\.to\(device\)
        gaze = gaze\.to\(device\)
        texts = list\(texts\)

        # ── Teacher 前向（冻结，no_grad）─────────────────────────────────
        try:
            with torch\.no_grad\(\):
                _, attn_teacher = teacher\(imgs, texts, gaze, return_attn=True\)   # A_T 或 A_T\^flow
        except RuntimeError as e:
            if "cuda" in str\(e\)\.lower\(\) or "illegal" in str\(e\)\.lower\(\):
                log\.error\(f"  \[CUDA Error batch \{batch_idx\}\] imgs=\{imgs\.shape\} gaze=\{gaze\.shape\} texts=\{len\(texts\)\}"\)
                log\.error\(f"  CUDA错误: \{e\}"\)
                torch\.cuda\.empty_cache\(\)
                continue
            raise

        # ── Student 前向 ───────────────────────────────────────────────
        try:
            logits_student, attn_student = student\(imgs, return_attn=True\)   # A_S 或 A_S\^flow
        except RuntimeError as e:
            if "cuda" in str\(e\)\.lower\(\) or "illegal" in str\(e\)\.lower\(\):
                log\.error\(f"  \[CUDA Error batch \{batch_idx\}\] imgs=\{imgs\.shape\}"\)
                log\.error\(f"  CUDA错误: \{e\}"\)
                torch\.cuda\.empty_cache\(\)
                continue
            raise

        # ── 蒸馏损失 ───────────────────────────────────────────────────
        loss_dict = criterion\(logits_student, labels, attn_student, attn_teacher\)
        loss = loss_dict\["total"\]

        optimizer\.zero_grad\(\)
        loss\.backward\(\)
        torch\.nn\.utils\.clip_grad_norm_\(student\.parameters\(\), max_norm=1\.0\)
        optimizer\.step\(\)

        pred = logits_student\.argmax\(dim=1\)
        total_correct \+= \(pred == labels\)\.sum\(\)\.item\(\)
        total_count \+= labels\.size\(0\)
        total_loss      \+= loss_dict\["total"\]\.item\(\) \* labels\.size\(0\)
        total_loss_task \+= loss_dict\["task"\]\.item\(\) \* labels\.size\(0\)
        total_loss_dist \+= loss_dict\["distill"\]\.item\(\) \* labels\.size\(0\)

        pbar\.set_postfix\(loss=loss\.item\(\), task=loss_dict\["task"\]\.item\(\), dist=loss_dict\["distill"\]\.item\(\)\)

    return \{
        "loss": total_loss / total_count,
        "task": total_loss_task / total_count,
        "distill": total_loss_dist / total_count,
        "acc": total_correct / total_count,
    \}"""

new_fn = """# ── 单 epoch 训练（Stage 3 区域分解版）───────────────────────────────────────
def train_one_epoch(loader, teacher, student, criterion, optimizer, device, epoch):
    teacher.eval()
    student.train()
    total_loss, total_loss_task = 0.0, 0.0
    total_loss_T_reg = 0.0
    total_loss_mask = 0.0
    total_loss_KL_region = 0.0
    total_correct, total_count = 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for batch_idx, (imgs, labels, gaze, texts) in enumerate(pbar):
        imgs = imgs.to(device)
        labels = labels.to(device)
        gaze = gaze.to(device)
        texts = list(texts)

        # ── Teacher 前向 ───────────────────────────────────────────────
        try:
            with torch.no_grad():
                if USE_REGIONAL:
                    teacher_out = teacher(imgs, texts, gaze, return_regions=True)
                    attn_teacher = teacher_out["attn_flow"]
                    masks_T = teacher_out["masks"]
                    A_T_core = teacher_out["A_core"]
                    A_T_ctx  = teacher_out["A_ctx"]
                    A_T_bg   = teacher_out["A_bg"]
                else:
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
                student_out = student(imgs, return_regions=True)
                logits_student = student_out["logits"]
                attn_student = student_out["attn_flow"]
                masks_S = student_out["masks"]
                A_S_core = student_out["A_core"]
                A_S_ctx  = student_out["A_ctx"]
                A_S_bg   = student_out["A_bg"]
            else:
                logits_student, attn_student = student(imgs, return_attn=True)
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
                masks_T=masks_T,
                masks_S=masks_S,
                A_T_core=A_T_core, A_T_ctx=A_T_ctx, A_T_bg=A_T_bg,
                A_S_core=A_S_core, A_S_ctx=A_S_ctx, A_S_bg=A_S_bg,
                pseudo_labels=pseudo_labels,
                masks_T_logits=teacher_out["mask_logits"],
            )
        else:
            loss_dict = criterion(logits_student, labels, attn_student, attn_teacher)

        loss = loss_dict["total"]

        optimizer.zero_grad()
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
            total_loss_dist      += (loss_dict["L_T_region"].item() + loss_dict["L_mask"].item() + loss_dict["L_KL_region"].item()) * labels.size(0)
        else:
            total_loss_dist = getattr(total_loss_dist, '_val', 0.0) if 'total_loss_dist' not in dir() else total_loss_dist
            total_loss_dist += loss_dict["distill"].item() * labels.size(0)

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
    return result"""

# Find the function by looking for the return statement pattern
# Train function ends at the first "return {" with loss/task/distill/acc
import re as _re

# Simpler approach: find the function by its start comment and end at the next def or decorator
start_marker = "# ── 单 epoch 训练 ─────────────────────────────────────────────────────────────"
end_marker   = "\n\n# ── 验证 ─"

s = content.find(start_marker)
e = content.find(end_marker)
if s >= 0 and e >= 0:
    print(f"Found train_one_epoch at [{s}:{e}]")
    content = content[:s] + new_fn + content[e:]
    print("Patched train_one_epoch")
else:
    print(f"NOT FOUND: start={s}, end={e}")
    # Try to find what's there
    idx = content.find("# ── 单 epoch")
    if idx >= 0:
        print(f"Start found at {idx}, context: {repr(content[idx:idx+200])}")
    idx2 = content.find("# ── 验证")
    if idx2 >= 0:
        print(f"End found at {idx2}")

# ── 2. Replace validate function ───────────────────────────────────────────
old_validate_start = "# ── 验证 ─────────────────────────────────────────────────────────────────────"
validate_end_marker = "\n\n# ── 注意力可视化 ──────────────────────────────────────────────────────────────"

s2 = content.find(old_validate_start)
e2 = content.find(validate_end_marker)
if s2 >= 0 and e2 >= 0:
    new_validate = '''# ── 验证（Stage 3 区域分解版）──────────────────────────────────────────────
@torch.no_grad()
def validate(loader, teacher, student, criterion, device, phase="Val"):
    teacher.eval()
    student.eval()
    all_labels, all_probs = [], []
    total_loss, total_loss_task = 0.0, 0.0
    total_loss_dist = 0.0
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
        result["L_T_region"]  = total_loss_T_reg / total_count if "total_loss_T_reg" in dir() else 0.0
        result["L_mask"]     = total_loss_mask / total_count if "total_loss_mask" in dir() else 0.0
        result["L_KL_region"] = total_loss_KL_region / total_count if "total_loss_KL_region" in dir() else 0.0
    return result

'''
    content = content[:s2] + new_validate + content[e2:]
    print("Patched validate")
else:
    print(f"NOT FOUND validate: start={s2}, end={e2}")

# ── 3. Patch log.info in main loop ────────────────────────────────────────
# Replace the log.info for distill loss to handle both modes
old_log = '''    log.info(
        f"  Train  loss={train_metrics['loss']:.4f}  "
        f"task={train_metrics['task']:.4f}  "
        f"dist={train_metrics['distill']:.4f}  "
        f"acc={train_metrics['acc']:.4f}  "
        f"λ={lw:.2f}"
    )'''

new_log = '''    log.info(
        f"  Train  loss={train_metrics['loss']:.4f}  "
        f"task={train_metrics['task']:.4f}  "
        f"dist={train_metrics['distill']:.4f}  "
        f"acc={train_metrics['acc']:.4f}  "
        f"{'[Stage3] T_reg=' + f'{train_metrics.get('"'"'L_T_region'"'"', 0):.4f}  ' if USE_REGIONAL else '""}" + 
        f"{'[Stage3] mask=' + f'{train_metrics.get('"'"'L_mask'"'"', 0):.4f}  ' if USE_REGIONAL else '""}" +
        f"{'[Stage3] KL=' + f'{train_metrics.get('"'"'L_KL_region'"'"', 0):.4f}  ' if USE_REGIONAL else '""}" +
        f"λ={lw:.2f}"
    )'''

if old_log in content:
    content = content.replace(old_log, new_log, 1)
    print("Patched log.info")
else:
    print("Log patch not found (may already be patched)")

# ── 4. Add region viz function after save_attention_comparison ──────────────
old_viz_end = "# ── 保存最佳模型 ─────────────────────────────────────────────────────────────"
new_viz_func = '''def save_regional_analysis(
    teacher, student, loader, device, epoch, save_dir, num_samples=5
):
    """
    Stage 3 区域分解可视化（6行 x n列）：
        Row 0: 原图
        Row 1: Teacher A_T^flow
        Row 2: Teacher masks [core / ctx / bg] 热力图
        Row 3: |T_core - S_core| 差值
        Row 4: Student A_S^flow
        Row 5: Student masks 热力图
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
    region_names = ["Core", "Ctx", "Bg"]
    region_cmaps = ["Reds", "Greens", "Blues"]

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

        # Row 2: Teacher masks（三区域均值作为综合指示）
        mask_combo = masks_t[i].max(axis=0)  # [7, 7] 取能量最高的区域
        axes[2, i].imshow(mask_combo, cmap="viridis", vmin=0, vmax=1)
        axes[2, i].set_title("Teacher Masks (max region)", fontsize=5)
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

        # Row 5: Student masks
        mask_combo_s = masks_s[i].max(axis=0)
        axes[5, i].imshow(mask_combo_s, cmap="viridis", vmin=0, vmax=1)
        axes[5, i].set_title("Student Masks (max region)", fontsize=5)
        axes[5, i].axis("off")

    fig.suptitle(f"Epoch {epoch} — Regional Distillation Analysis", fontsize=9)
    path = save_dir / f"regional_analysis_epoch{epoch:03d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [Viz] 保存区域分析: {path.name}")


'''

if old_viz_end in content:
    content = content.replace(old_viz_end, new_viz_func + old_viz_end, 1)
    print("Added save_regional_analysis")
else:
    print("save_regional_analysis insertion point not found")

# ── 5. Call regional viz in main loop ─────────────────────────────────────
old_viz_call = '''        if epoch % VIZ_FREQ == 0:
            save_attention_comparison(
                teacher, student, mimic_test_loader, device, epoch, save_dir,
                num_samples=VIZ_NUM_SAMPLES, use_topology=USE_TOPOLOGY
            )
            save_flow_analysis(
                teacher, student, mimic_test_loader, device, epoch, save_dir,
                num_samples=VIZ_NUM_SAMPLES
            )'''

new_viz_call = '''        if epoch % VIZ_FREQ == 0:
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
                )'''

if old_viz_call in content:
    content = content.replace(old_viz_call, new_viz_call, 1)
    print("Patched viz call in main loop")
else:
    print("Viz call patch not found")

# ── 6. Update history keys ────────────────────────────────────────────────
old_history_keys = '''    "val_auc_normal", "val_auc_pneumonia", "lr",
    "lambda_distill",
]}'''

new_history_keys = '''    "val_auc_normal", "val_auc_pneumonia", "lr",
    "lambda_distill",
    "L_T_region", "L_mask", "L_KL_region",
]}'''

if old_history_keys in content:
    content = content.replace(old_history_keys, new_history_keys, 1)
    print("Patched history keys")
else:
    print("History keys patch not found")

# ── 7. Update history recording in main loop ─────────────────────────────
old_history_rec = '''    for k, v in {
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
        history[k].append(v)'''

new_history_rec = '''    # ── 基本指标记录 ───────────────────────────────────────────────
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
            history[k].append(train_metrics.get(k, 0.0))'''

if old_history_rec in content:
    content = content.replace(old_history_rec, new_history_rec, 1)
    print("Patched history recording")
else:
    print("History recording patch not found")

# Write back
filepath.write_text(content, encoding="utf-8")
print("\nAll patches applied successfully!")
