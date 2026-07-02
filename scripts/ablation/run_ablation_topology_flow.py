"""
Phase 4 消融实验：拓扑流 vs 三分区域蒸馏
================================================
实验设计（2维度对比）：

    USE_TOPOLOGY  USE_REGIONAL
Exp 0 (拓扑)      True           False     仅拓扑流蒸馏 A^flow，无区域分解
Exp 1 (区域)      False          True     仅区域蒸馏 A，有三分区域分解

运行方式：
    python run_ablation_topology_flow.py            # 运行全部 2 组
    python run_ablation_topology_flow.py --exp 0   # 仅运行实验 0
    python run_ablation_topology_flow.py --exp 1   # 仅运行实验 1

输出目录：
    output/ablation/exp0__topo/
    output/ablation/exp1__regional/
"""

import os
import sys
import time
import json
import argparse
import logging
import subprocess
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── 实验配置 ────────────────────────────────────────────────────────────────
_EXP_CONFIG = {
    0: {
        "name": "拓扑流蒸馏 (Topology Flow)",
        "short": "topo",
        "USE_TOPOLOGY": True,
        "USE_REGIONAL": False,
        "USE_ADAPTIVE_GATING": False,
        "color": "\033[93m",   # 黄色
    },
    1: {
        "name": "三分区域蒸馏 (Regional)",
        "short": "regional",
        "USE_TOPOLOGY": False,
        "USE_REGIONAL": True,
        "USE_ADAPTIVE_GATING": False,
        "color": "\033[94m",   # 蓝色
    },
}

ABLATION_OUTPUT_BASE = PROJECT_ROOT / "output" / "ablation"


def _make_launcher_script(exp_id: int, cfg: dict, script_path: str) -> tuple:
    """
    生成临时实验脚本。
    通过字符串替换动态修改 train_topology_flow.py 中的开关，
    保存到独立子目录后运行。
    """
    EXP_DIR = Path(ABLATION_OUTPUT_BASE) / f"exp{exp_id}__{cfg['short']}"
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    log_file = EXP_DIR / "experiment.log"

    # 读取原始训练脚本
    with open(script_path, "r", encoding="utf-8") as f:
        src = f.read()

    # ── 修复：确保模块路径正确 ───────────────────────────────────────────────
    # 临时脚本路径: output/ablation/exp{id}__short/_run_exp{id}.py
    # 路径层级: _run_expX.py → expX__short/ → ablation/ → output/ → 项目根目录
    lines = src.split('\n')
    insert_idx = 0
    for i, line in enumerate(lines):
        if line.startswith("import ") or line.startswith("from "):
            insert_idx = i
            break
    path_fix = (
        "import sys\n"
        "from pathlib import Path\n"
        "_PRJ = Path(__file__).parent.parent.parent.parent\n"
        "if str(_PRJ) not in sys.path:\n"
        "    sys.path.insert(0, str(_PRJ))\n"
        "\n"
    )
    lines.insert(insert_idx, path_fix)
    src = '\n'.join(lines)

    # ── 替换 1: 顶部模式开关 ────────────────────────────────────────────────
    src = src.replace(
        "USE_TOPOLOGY = True   # True → 蒸馏 A^flow，False → 蒸馏 A（Phase 3 对比基线）",
        f"USE_TOPOLOGY = {cfg['USE_TOPOLOGY']}   # [Ablation Exp {exp_id}]"
    )
    src = src.replace(
        "USE_REGIONAL = True   # True → 开启三分区域蒸馏",
        f"USE_REGIONAL = {cfg['USE_REGIONAL']}   # [Ablation Exp {exp_id}]"
    )
    src = src.replace(
        "USE_ADAPTIVE_GATING = True   # True → 开启 Stage 4 动态权重门控（默认 True，设为 False 可退化回 Stage 3）",
        f"USE_ADAPTIVE_GATING = {cfg['USE_ADAPTIVE_GATING']}   # [Ablation Exp {exp_id}]"
    )

    # ── 替换 2: save_dir 显式指定 ───────────────────────────────────────────
    exp_dir_escaped = str(EXP_DIR).replace("\\", "\\\\")
    src = src.replace(
        'save_dir = Path(OUTPUT_DIR).parent / f"phase4_topology_flow{\'__with\' if USE_TOPOLOGY else \'__no\'}"',
        f'save_dir = Path(r"{exp_dir_escaped}")'
    )

    # ── 替换 3: 日志标识 ─────────────────────────────────────────────────────
    src = src.replace(
        'log.info(f"=== Phase 4 Topology Flow 训练 ===")',
        f'log.info(f"=== Ablation Exp {exp_id}: {cfg["name"]} ===")'
    )

    # ── 替换 4: 训练主循环日志标题 ─────────────────────────────────────────
    src = src.replace(
        '"         f"开始 Topology Flow 蒸馏训练\\n"',
        f'"         f"消融实验 {exp_id}：{cfg["name"]}\\n"'
    )

    # ── 替换 5: 模型保存前缀 ────────────────────────────────────────────────
    src = src.replace(
        'prefix="topology"',
        f'prefix="exp{exp_id}_topology"'
    )

    tmp_script = EXP_DIR / f"_run_exp{exp_id}.py"
    with open(tmp_script, "w", encoding="utf-8") as f:
        f.write(src)

    return str(tmp_script), str(log_file), str(EXP_DIR)


def run_single_experiment(exp_id: int, cfg: dict, script_path: str, verbose: bool = True):
    """运行单个消融实验"""
    color = cfg["color"]
    RESET = "\033[0m"

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"{color}[Exp {exp_id}] {cfg['name']}{RESET}")
        print(f"  USE_TOPOLOGY     = {cfg['USE_TOPOLOGY']}")
        print(f"  USE_REGIONAL     = {cfg['USE_REGIONAL']}")
        print(f"  USE_ADAPTIVE_GATING = {cfg['USE_ADAPTIVE_GATING']}")
        print(f"{'=' * 70}")

    tmp_script, log_file, exp_dir = _make_launcher_script(exp_id, cfg, script_path)

    t0 = time.time()
    cmd = [sys.executable, tmp_script]

    with open(log_file, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            log_fh.write(line)
            log_fh.flush()
            if verbose:
                print(line, end="")
        proc.wait()
        exit_code = proc.returncode

    elapsed = time.time() - t0

    result = {
        "exp_id": exp_id,
        "name": cfg["name"],
        "short": cfg["short"],
        "USE_TOPOLOGY": cfg["USE_TOPOLOGY"],
        "USE_REGIONAL": cfg["USE_REGIONAL"],
        "USE_ADAPTIVE_GATING": cfg["USE_ADAPTIVE_GATING"],
        "exit_code": exit_code,
        "elapsed_minutes": round(elapsed / 60, 1),
        "output_dir": exp_dir,
        "log_file": log_file,
        "success": exit_code == 0,
    }

    best_auc = _parse_best_auc(log_file)
    if best_auc is not None:
        result["best_auc"] = best_auc

    return result


def _parse_best_auc(log_path: str):
    """从日志中解析最后一个最佳 AUC 值"""
    best = None
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "新最佳 AUC=" in line:
                    try:
                        best = float(line.split("AUC=")[-1].strip())
                    except (ValueError, IndexError):
                        pass
    except Exception:
        pass
    return best


def _generate_summary_table(results: list):
    """生成并打印汇总表格"""
    headers = ["Exp", "模型", "Topo", "Reg", "Best AUC", "耗时(min)", "状态"]
    col_widths = [5, 34, 6, 5, 10, 11, 8]

    def fmt_row(cells):
        return " | ".join(cells[i].ljust(col_widths[i]) for i in range(len(cells)))

    sep = "-+-".join("-" * w for w in col_widths)

    lines = []
    lines.append("\n")
    lines.append("=" * (sum(col_widths) + 3 * (len(col_widths) - 1)))
    lines.append("  Phase 4 消融实验汇总结果")
    lines.append("=" * (sum(col_widths) + 3 * (len(col_widths) - 1)))
    lines.append(fmt_row(headers))
    lines.append(sep)

    for r in results:
        auc_str = f"{r['best_auc']:.4f}" if "best_auc" in r and r["best_auc"] is not None else "N/A"
        status = "OK" if r["success"] else "FAIL"
        cells = [
            str(r["exp_id"]),
            r["name"],
            "√" if r["USE_TOPOLOGY"] else "×",
            "√" if r["USE_REGIONAL"] else "×",
            auc_str,
            str(r["elapsed_minutes"]),
            status,
        ]
        lines.append(fmt_row(cells))

    lines.append(sep)
    lines.append("")

    # 贡献度分析
    completed = [r for r in results if r["success"] and "best_auc" in r and r["best_auc"] is not None]
    if len(completed) == 2:
        topo = completed[0] if completed[0]["exp_id"] == 0 else completed[1]
        reg = completed[1] if completed[0]["exp_id"] == 0 else completed[0]
        delta = reg["best_auc"] - topo["best_auc"]
        lines.append(f"  结论：区域蒸馏 vs 拓扑蒸馏 ΔAUC = {delta:+.4f}")
        winner = "拓扑流" if topo["best_auc"] > reg["best_auc"] else "三分区域"
        lines.append(f"  → 两者中更优: {winner} (AUC={max(topo['best_auc'], reg['best_auc']):.4f})")

    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Phase 4 消融实验")
    parser.add_argument(
        "--exp", "-e",
        type=int,
        nargs="+",
        choices=[0, 1],
        default=[0, 1],
        help="指定运行哪些实验（默认全部）",
    )
    parser.add_argument(
        "--script", "-s",
        type=str,
        default="scripts/train/train_topology_flow.py",
        help="训练脚本路径（默认 scripts/train/train_topology_flow.py）",
    )
    parser.add_argument("--quiet", "-q", action="store_true", help="静默模式")
    parser.add_argument("--skip-existing", action="store_true", help="跳过已有结果的实验")
    args = parser.parse_args()

    script_path = Path(args.script)
    if not script_path.is_absolute():
        script_path = PROJECT_ROOT / script_path
    if not script_path.exists():
        print(f"[错误] 找不到训练脚本: {script_path}")
        sys.exit(1)

    exp_list = sorted(set(args.exp))
    print(f"\n[INFO] 将运行实验: {exp_list}")
    print(f"[INFO] 脚本: {script_path}")
    print(f"[INFO] 输出根目录: {ABLATION_OUTPUT_BASE}")

    results = []
    start_time = time.time()

    for exp_id in exp_list:
        cfg = _EXP_CONFIG[exp_id]
        exp_dir = Path(ABLATION_OUTPUT_BASE) / f"exp{exp_id}__{cfg['short']}"

        if args.skip_existing:
            existing = exp_dir / f"exp{exp_id}_topology_best_model.pth"
            if existing.exists():
                log_file = exp_dir / "experiment.log"
                best_auc = _parse_best_auc(str(log_file)) if log_file.exists() else None
                results.append({
                    "exp_id": exp_id, "name": cfg["name"], "short": cfg["short"],
                    "USE_TOPOLOGY": cfg["USE_TOPOLOGY"], "USE_REGIONAL": cfg["USE_REGIONAL"],
                    "USE_ADAPTIVE_GATING": cfg["USE_ADAPTIVE_GATING"],
                    "exit_code": 0, "elapsed_minutes": 0,
                    "output_dir": str(exp_dir), "log_file": str(log_file),
                    "success": True, "best_auc": best_auc,
                })
                print(f"\n[跳过] Exp {exp_id} 已完成，跳过")
                continue

        result = run_single_experiment(exp_id, cfg, str(script_path), verbose=not args.quiet)
        results.append(result)

        if result["success"]:
            auc_str = f"AUC={result['best_auc']:.4f}" if "best_auc" in result else "AUC=N/A"
            print(f"\n[Exp {exp_id}] 完成！{auc_str}，耗时 {result['elapsed_minutes']} min")
        else:
            print(f"\n[Exp {exp_id}] 失败！exit_code={result['exit_code']}，查看日志: {result['log_file']}")

    total_elapsed = (time.time() - start_time) / 60
    summary = _generate_summary_table(results)
    print(summary)

    summary_file = Path(ABLATION_OUTPUT_BASE) / "ablation_summary.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_elapsed_minutes": round(total_elapsed, 1),
            "experiments": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"[INFO] 汇总已保存: {summary_file}")
    print(f"[INFO] 总耗时: {total_elapsed:.1f} min")


if __name__ == "__main__":
    main()
