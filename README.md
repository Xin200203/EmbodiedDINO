# EmbodiedDINO: Stabilizing Online 3D Instance Segmentation with Dense Visual Representations

Xinyi Xie and Weifeng Ge · Fudan University · AAAI-27

[Project page](https://xin200203.github.io/EmbodiedDINO/) · [Extended paper](docs/assets/EmbodiedDINO.pdf) · [Download code](docs/assets/EmbodiedDINO-code.zip) · [ScanNet200 configs](scannet200/configs/codex_v5/) · [Transfer configs](transfer/configs/codex_v5/)

EmbodiedDINO lifts dense DINOv2 features from posed RGB-D frames into the visible 3D observation before decoding instance proposals. This release contains two research workspaces with different model implementations. Run each in a separate shell with its own working directory and Python path.

## Environment

The original experiments used Linux with NVIDIA GPUs. Install a compatible PyTorch build and matching CUDA extensions before installing the additional packages in each workspace's `requirements.txt`.

| Component | ScanNet200 | Transfer |
| --- | --- | --- |
| Python | 3.8.18 | 3.8.20 |
| PyTorch / torchvision | 1.13.1+cu117 / 0.14.1+cu117 | 1.13.1+cu116 / 0.14.1+cu116 |
| torch-scatter | 2.1.1+pt113cu117 | 2.1.2 |
| spconv | spconv-cu117 2.3.6 | spconv 2.3.6 |
| Ultralytics | 8.0.196 | 8.0.120 |

Both environments used MinkowskiEngine 0.5.4, MMEngine 0.10.7, MMCV 2.1.0, MMDetection 3.2.0, MMDetection3D 1.4.0, networkx 3.1 and easydict 1.13. These are reference versions from the original runs. A clean installation and GPU evaluation have not been verified with this distribution.

## Data and weights

Obtain the datasets and weights under their respective terms. This repository excludes raw scans, processed point clouds, feature caches, annotation pickles and model checkpoints. The [preparation scripts](preparation/) require separately obtained dataset splits and label mappings. Place the ScanNet split files (scannetv2_train.txt, scannetv2_val.txt and scannetv2_test.txt) and scannetv2-labels.combined.tsv in the relevant meta_data/ directories. SceneNN also reads the TSV from scenenn-mv/. Copy the relevant preparation directories into the selected workspace's `data/` before following the upstream instructions. Interpret paths relative to that workspace.

- ScanNet200 uses [reconstructed scenes](preparation/scannet200/README.md), [single views](preparation/scannet200-sv/README.md) and [multi-view sequences](preparation/scannet200-mv/README.md). Point `data/scannet200-mv_fast/` at the processed multi-view data with the train and validation info files.
- Place the shared single-view initialization at `checkpoints/single_view.pth` and the DINOv2 ViT-L/14 register weights at `checkpoints/dinov2_vitl14_reg4_pretrain.pth`. The scripts use the DINOv2 implementation via PyTorch Hub.
- For transfer, prepare [SceneNN](preparation/scenenn-mv/README.md) and [3RScan](preparation/3RScan-mv/README.md) under `data/scenenn-mv/` and `data/3RScan-mv/`. Build caches keyed to their validation RGB frames and poses under `cache/scenenn_420x560_fp16/` and `cache/3rscan_420x742_fp16/`. Adapt the manifest inputs and extraction dimensions to each dataset.

## ScanNet200

From the repository root, after preparing the inputs above:

```bash
cd scannet200
export PYTHONPATH="$PWD"
python -c 'import oneformer3d; print(oneformer3d.__file__)'
python scripts/codex_tools/build_mv_dino_manifest.py \
  --cache-root cache/scannet200 --out-dir manifests
python scripts/codex_tools/extract_mv_dino_cache.py \
  --manifest manifests/scannet200_mv_fast_dino_used_frames_manifest.jsonl \
  --cache-root cache/scannet200 --summary manifests/extraction.json
cfg=configs/codex_v5/AutoSeg3D_scannet200_stage1_v5ab1_offline_dino_injection_only.py
python tools/train.py "$cfg"
python tools/test.py "$cfg" /path/to/trained_checkpoint.pth
```

Use `v5ab0_autoseg_clean_sameinit` for the matched host and `v5ab1_offline_dino_injection_only` for dense feature injection. Both default to seed 2050318485 and have seed 7 and 123 variants. The `v5cls0` and `v5cls1` configs select the 198-class comparison. Match the initial weights, split, seed, training budget, checkpoint and evaluator before comparing measurements.

## Transfer

In a fresh shell from the repository root:

```bash
cd transfer
export PYTHONPATH="$PWD"
python tools/test.py configs/codex_v5/AutoSeg3D_v5ab1_eval_scenenn.py /path/to/trained_checkpoint.pth
python tools/test.py configs/codex_v5/AutoSeg3D_v5ab1_eval_3rscan.py /path/to/trained_checkpoint.pth
```

For each baseline run use the corresponding `v5ab0` configuration and host checkpoint.

## Attribution

This implementation builds on AutoSeg3D and EmbodiedSAM. The [upstream MIT license](LICENSE) and existing copyright notices are preserved. Dataset, pretrained weight and third-party dependency terms apply separately.
