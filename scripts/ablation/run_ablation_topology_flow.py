"""
Run Phase-4 ablation experiments for topology flow and regional distillation.

The script creates temporary training scripts with different feature switches,
runs each ablation setting, parses the best AUC from logs, and writes a compact
summary table under the ablation output directory.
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

# Implementation note.
_EXP_CONFIG = {
    0: {
        "name": "(Topology Flow)",
        "short": "topo",
        "USE_TOPOLOGY": True,
        "USE_REGIONAL": False,
        "USE_ADAPTIVE_GATING": False,
        "color": "\033[93m",   # info 
    },
    1: {
        "name": "(Regional)",
        "short": "regional",
        "USE_TOPOLOGY": False,
        "USE_REGIONAL": True,
        "USE_ADAPTIVE_GATING": False,
        "color": "\033[94m",   # info 
    },
}

ABLATION_OUTPUT_BASE = PROJECT_ROOT / "output" / "ablation"


def _make_launcher_script(exp_id: int, cfg: dict, script_path: str) -> tuple:
    """
    # Implementation note.
    # Implementation note.
    # Implementation note.
    """
    EXP_DIR = Path(ABLATION_OUTPUT_BASE) / f"exp{exp_id}__{cfg['short']}"
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    log_file = EXP_DIR / "experiment.log"

    # Implementation note.
    with open(script_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Implementation note.
    # Implementation note.
    # Implementation note.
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

    # Implementation note.
    src = src.replace(
        "USE_TOPOLOGY = True   # True → use A^flow, False → info  A(Phase 3 info)",
        f"USE_TOPOLOGY = {cfg['USE_TOPOLOGY']}   # [Ablation Exp {exp_id}]"
)
    src = src.replace(
        "USE_REGIONAL = True   # True → info ",
        f"USE_REGIONAL = {cfg['USE_REGIONAL']}   # [Ablation Exp {exp_id}]"
)
    src = src.replace(
        "USE_ADAPTIVE_GATING = True   # True → info  Stage 4 (info  True, info  False info  Stage 3)",
        f"USE_ADAPTIVE_GATING = {cfg['USE_ADAPTIVE_GATING']}   # [Ablation Exp {exp_id}]"
)

    # Checkpoint handling.
    exp_dir_escaped = str(EXP_DIR).replace("\\", "\\\\")
    src = src.replace(
        'save_dir = Path(OUTPUT_DIR).parent / f"phase4_topology_flow{\'__with\' if USE_TOPOLOGY else \'__no\'}"',
        f'save_dir = Path(r"{exp_dir_escaped}")'
)

    # Implementation note.
    src = src.replace(
        'log.info(f"=== Phase 4 Topology Flow info ===")',
        f'log.info(f"=== Ablation Exp {exp_id}: {cfg["name"]} ===")'
)

    # Implementation note.
    src = src.replace(
        '"         f"info  Topology Flow info \\n"',
        f'"         f"info {exp_id}: {cfg["name"]}\\n"'
)

    # Implementation note.
    src = src.replace(
        'prefix="topology"',
        f'prefix="exp{exp_id}_topology"'
)

    tmp_script = EXP_DIR / f"_run_exp{exp_id}.py"
    with open(tmp_script, "w", encoding="utf-8") as f:
        f.write(src)

    return str(tmp_script), str(log_file), str(EXP_DIR)


def run_single_experiment(exp_id: int, cfg: dict, script_path: str, verbose: bool = True):
    """Implementation note"""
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
    """Compute classification metrics."""
    best = None
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "best AUC=" in line:
                    try:
                        best = float(line.split("AUC=")[-1].strip())
                    except (ValueError, IndexError):
                        pass
    except Exception:
        pass
    return best


def _generate_summary_table(results: list):
    """Implementation note"""
    headers = ["Exp", "info ", "Topo", "Reg", "Best AUC", "(min)", "info "]
    col_widths = [5, 34, 6, 5, 10, 11, 8]

    def fmt_row(cells):
        return " | ".join(cells[i].ljust(col_widths[i]) for i in range(len(cells)))

    sep = "-+-".join("-" * w for w in col_widths)

    lines = []
    lines.append("\n")
    lines.append("=" * (sum(col_widths) + 3 * (len(col_widths) - 1)))
    lines.append("  Phase 4 info ")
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

    # Implementation note.
    completed = [r for r in results if r["success"] and "best_auc" in r and r["best_auc"] is not None]
    if len(completed) == 2:
        topo = completed[0] if completed[0]["exp_id"] == 0 else completed[1]
        reg = completed[1] if completed[0]["exp_id"] == 0 else completed[0]
        delta = reg["best_auc"] - topo["best_auc"]
        lines.append(f"  info  vs info ΔAUC = {delta:+.4f}")
        winner = "info " if topo["best_auc"] > reg["best_auc"] else "info "
        lines.append(f"  → Info: {winner} (AUC={max(topo['best_auc'], reg['best_auc']):.4f})")

    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Phase 4 info ")
    parser.add_argument(
        "--exp", "-e",
        type=int,
        nargs="+",
        choices=[0, 1],
        default=[0, 1],
        help="",
)
    parser.add_argument(
        "--script", "-s",
        type=str,
        default="scripts/train/train_topology_flow.py",
        help="(info  scripts/train/train_topology_flow.py)",
)
    parser.add_argument("--quiet", "-q", action="store_true", help="info ")
    parser.add_argument("--skip-existing", action="store_true", help="info ")
    args = parser.parse_args()

    script_path = Path(args.script)
    if not script_path.is_absolute():
        script_path = PROJECT_ROOT / script_path
    if not script_path.exists():
        print(f"[INFO] Info: {script_path}")
        sys.exit(1)

    exp_list = sorted(set(args.exp))
    print(f"\n[INFO] Info: {exp_list}")
    print(f"[INFO] Info: {script_path}")
    print(f"[INFO] Info: {ABLATION_OUTPUT_BASE}")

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
                print(f"\n[INFO] Exp {exp_id} info ")
                continue

        result = run_single_experiment(exp_id, cfg, str(script_path), verbose=not args.quiet)
        results.append(result)

        if result["success"]:
            auc_str = f"AUC={result['best_auc']:.4f}" if "best_auc" in result else "AUC=N/A"
            print(f"\n[Exp {exp_id}] info ！{auc_str}, info {result['elapsed_minutes']} min")
        else:
            print(f"\n[Exp {exp_id}] info ！exit_code={result['exit_code']}, Info: {result['log_file']}")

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

    print(f"[INFO] Info: {summary_file}")
    print(f"[INFO] Info: {total_elapsed:.1f} min")


if __name__ == "__main__":
    main()
