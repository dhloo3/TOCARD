# ToCARD

Topology-aware Collaborative Adaptive Region Distillation (ToCARD) for generalizable chest X-ray classification.

This anonymous code release contains the reusable implementation and experiment entry points for training and evaluating ToCARD. Large datasets, pretrained weights, generated checkpoints, logs, manuscript files, rebuttal files, and third-party baseline repositories are intentionally excluded.

## Repository Structure

```text
tocard/
  config.py                 Shared experiment configuration and default paths
  paths.py                  Repository-root path helpers
  data/                     Dataset readers and dataloader builders
  models/                   Teacher, student, topology-flow, and region modules
  losses/                   Distillation losses

scripts/
  train/                    Training entry points
  evaluate/                 Cross-domain and zero-shot evaluation scripts
  prepare/                  Dataset label-mapping utilities
  diagnostics/              Data sanity checks
  ablation/                 Topology/region ablation launcher
  maintenance/              Maintenance scripts used during development
```

## Installation

Python 3.9+ is recommended. Install a PyTorch build matching your CUDA/CPU platform, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The tri-modal teacher uses a frozen PubMedBERT text encoder when available. For offline use, place PubMedBERT files under:

```text
models/pubmedbert/
```

If PubMedBERT is unavailable, the text encoder falls back to a zero embedding so architecture and checkpoint-loading checks can still run. Full teacher experiments should use PubMedBERT weights.

## Data Layout

Default paths are resolved relative to the repository root. Expected local folders are:

```text
mimic_part_jpg/
CheXpert-v1.0-small/
NIH ChestX-ray14/
PadChest_JPG2/
vinDR-cxr/
pretrain/
output/
models/pubmedbert/
```

These folders are ignored by `.gitignore` and are not distributed with this source release.

Prepare mapped CSV files for PadChest and VinDR-CXR:

```bash
python scripts/prepare/prepare_padchest_mapped_csvs.py
python scripts/prepare/prepare_vindr_mapped_csvs.py
```

## Training

Train the image-only student baseline:

```bash
python scripts/train/train_student.py
```

Train the tri-modal teacher:

```bash
python scripts/train/train_teacher_with_gaze.py
```

Run direct teacher-student distillation:

```bash
python scripts/train/train_distillation.py
```

Run the full topology/region distillation stage:

```bash
python scripts/train/train_topology_flow.py
```

Run topology-only and region-only ablations:

```bash
python scripts/ablation/run_ablation_topology_flow.py
```

## Evaluation

Evaluate CheXpert cross-domain transfer:

```bash
python scripts/evaluate/evaluate_cross_domain.py
```

Evaluate NIH, PadChest, or VinDR-CXR zero-shot transfer:

```bash
python scripts/evaluate/evaluate_zeroshot.py --dataset nih
python scripts/evaluate/evaluate_zeroshot.py --dataset padchest
python scripts/evaluate/evaluate_zeroshot.py --dataset vindr
```

Evaluate a specific checkpoint on a target dataset:

```bash
python scripts/evaluate/evaluate_zeroshot.py --dataset nih --model-path output/phase4_topology_flow__with/topology_best_model.pth --save-prefix tocard_full_nih
```

Generate CheXpert qualitative heatmap examples:

```bash
python scripts/evaluate/infer_chexpert_phase4_heatmaps.py --model-path output/phase4_topology_flow__with/topology_best_model.pth
```

## Notes

- Experiments use three classes: CHF, Normal, and Pneumonia.
- The student is image-only at inference time.
- The teacher uses image, report, and gaze during training to provide privileged attention/structure supervision.
- The topology/region modules are intended to add structure-aware spatial regularization; they are not expected to improve every threshold-dependent metric uniformly.
- External datasets and third-party baseline repositories are not included in this anonymous release.
