<h1 align="center">EmbodiedDINO</h1>
<p align="center">
  <strong>Stabilizing Online 3D Instance Segmentation with Dense Visual Representations</strong><br>
  AAAI 2027 · Xinyi Xie and Weifeng Ge · Fudan University
</p>
<p align="center">
  <a href="https://xin200203.github.io/EmbodiedDINO/">Project page</a> ·
  <a href="https://xin200203.github.io/EmbodiedDINO/assets/EmbodiedDINO.pdf?v=ready17">Paper and appendix (17 pages)</a> ·
  <a href="https://xin200203.github.io/EmbodiedDINO/assets/scan.mp4?v=cloud">Video (MP4)</a> ·
  <a href="#running-the-code">Run the code</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://xin200203.github.io/EmbodiedDINO/#demo">
    <img src="docs/assets/scan-preview.gif" width="840" alt="The RGB camera moves through a room as a colored point cloud grows and EmbodiedDINO assigns colors to individual 3D objects.">
  </a>
</p>

[Explore the synchronized replay](https://xin200203.github.io/EmbodiedDINO/#demo) · ScanNet200, scene0458_00. Drag the timeline to see how the map changes over 50 updates. The center shows observed surfaces in their original colors. On the right, each color identifies a predicted object.

## How it works

Two views of the same object can share very little visible geometry. EmbodiedDINO uses the appearance of the object in the current RGB frame to help recognize it across views.

A frozen DINOv2 encoder produces dense features that we project onto visible 3D points. The **object-level path** pools features within each lifted mask and updates the early 3D encoder. The **point-level path** fuses local features at four scales in the sparse decoder. Both operate before instance prediction, so the query decoder and online association rule stay unchanged.

<details>
<summary>View the network architecture</summary>

![Object-level features enter the sparse encoder and point-level features enter all four decoder scales.](https://xin200203.github.io/EmbodiedDINO/assets/fig2_pipeline.png)

[Figure 2 in the paper](https://xin200203.github.io/EmbodiedDINO/assets/EmbodiedDINO.pdf?v=ready17#page=2)

</details>

## Results

### Online instance segmentation on ScanNet200

On 312 validation scenes, EmbodiedDINO reaches **51.0 AP**, 4.8 points above AutoSeg3D-E. The first five rows below are published online results. The last two are three-seed means from our controlled comparison.

| Method | AP | AP50 | AP25 |
|:---|---:|---:|---:|
| SAM3D | 20.2 | 35.7 | 55.5 |
| ESAM | 42.2 | 63.7 | 79.6 |
| ESAM-E | 43.4 | 65.4 | 80.9 |
| AutoSeg3D | 45.5 | 66.7 | 81.0 |
| AutoSeg3D-E | 46.2 | 67.9 | 81.7 |
| Matched baseline | 44.7 | 66.0 | 80.7 |
| **EmbodiedDINO** | **51.0** | **72.3** | **83.8** |

### Which features matter?

Each entry gives the mean AP and sample standard deviation over three training seeds.

| ScanNet200 variant | Class-agnostic AP | Class-sensitive AP (198 classes) |
|:---|---:|---:|
| Matched baseline | 44.68 ± 0.48 | 15.13 ± 0.69 |
| Point-level fusion | 50.41 ± 0.40 | **27.69 ± 0.41** |
| EmbodiedDINO (point + object) | **51.01 ± 0.11** | 27.58 ± 0.84 |

Point-level fusion accounts for most of the gain. Adding object-level features improves class-agnostic AP by 0.60 points. We observe no additional gain in class-sensitive AP. [Per-seed results (Table A3)](https://xin200203.github.io/EmbodiedDINO/assets/EmbodiedDINO.pdf?v=ready17#page=12)

**Zero-shot transfer.** Without target-domain fine-tuning, AP rises from 27.6 to 33.6 on SceneNN. On 3RScan, AP changes from 14.2 to 14.3, with no clear improvement. [Transfer results (Table 5)](https://xin200203.github.io/EmbodiedDINO/assets/EmbodiedDINO.pdf?v=ready17#page=7)

## Running the code

**Release scope.** This repository includes the matched baseline, point-level DINOv2 fusion, data preparation and transfer evaluation. The training example below runs the point-level variant. The full model's mask-pooled encoder update and trained weights are not included.

[Download the code](https://xin200203.github.io/EmbodiedDINO/assets/EmbodiedDINO-code.zip) · [ScanNet200 configurations](scannet200/configs/codex_v5/) · [Transfer configurations](transfer/configs/codex_v5/)

Use separate shells for the two workspaces. Both define a package called `oneformer3d`, so set `PYTHONPATH` to the workspace you are running.

### Environment

The original experiments used Linux with NVIDIA GPUs. Install a compatible PyTorch build and matching CUDA extensions before installing the additional packages in [scannet200/requirements.txt](scannet200/requirements.txt) or [transfer/requirements.txt](transfer/requirements.txt).

| Component | ScanNet200 | Transfer |
| --- | --- | --- |
| Python | 3.8.18 | 3.8.20 |
| PyTorch / torchvision | 1.13.1+cu117 / 0.14.1+cu117 | 1.13.1+cu116 / 0.14.1+cu116 |
| torch-scatter | 2.1.1+pt113cu117 | 2.1.2 |
| spconv | spconv-cu117 2.3.6 | spconv 2.3.6 |
| Ultralytics | 8.0.196 | 8.0.120 |

Both environments used MinkowskiEngine 0.5.4, MMEngine 0.10.7, MMCV 2.1.0, MMDetection 3.2.0, MMDetection3D 1.4.0, networkx 3.1 and easydict 1.13. These are reference versions from the original runs. A clean installation and GPU evaluation have not been verified with this distribution.

### Data and weights

Obtain the datasets and weights under their respective terms. This repository excludes raw scans, processed point clouds, feature caches, annotation pickles and model checkpoints. The [preparation scripts](preparation/) require separately obtained dataset splits and label mappings. Place the ScanNet split files (scannetv2_train.txt, scannetv2_val.txt and scannetv2_test.txt) and scannetv2-labels.combined.tsv in the relevant meta_data/ directories. SceneNN also reads the TSV from scenenn-mv/. Copy the relevant preparation directories into the selected workspace's `data/` before following the upstream instructions. Interpret paths relative to that workspace.

- ScanNet200 uses [reconstructed scenes](preparation/scannet200/README.md), [single views](preparation/scannet200-sv/README.md) and [multi-view sequences](preparation/scannet200-mv/README.md). Point `data/scannet200-mv_fast/` at the processed multi-view data with the train and validation info files.
- In `checkpoints/`, save the shared single-view initialization as `single_view.pth` and the DINOv2 ViT-L/14 register weights as `dinov2_vitl14_reg4_pretrain.pth`. The scripts use the DINOv2 implementation via PyTorch Hub.
- For transfer, prepare [SceneNN](preparation/scenenn-mv/README.md) and [3RScan](preparation/3RScan-mv/README.md) under `data/scenenn-mv/` and `data/3RScan-mv/`. Build caches keyed to their validation RGB frames and poses under `cache/scenenn_420x560_fp16/` and `cache/3rscan_420x742_fp16/`. Adapt the manifest inputs and extraction dimensions to each dataset.

### ScanNet200 training and evaluation

From the repository root, build the frame manifest, cache DINOv2 features and train the point-level model. Replace the checkpoint path with the checkpoint you want to evaluate.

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

Use [v5ab0](scannet200/configs/codex_v5/AutoSeg3D_scannet200_stage1_v5ab0_autoseg_clean_sameinit.py) for the matched baseline and [v5ab1](scannet200/configs/codex_v5/AutoSeg3D_scannet200_stage1_v5ab1_offline_dino_injection_only.py) for point-level fusion. Both default to seed 2050318485 and have seed 7 and 123 variants. The `v5cls0` and `v5cls1` configs select the 198-class comparison. Match the initial weights, split, seed, training budget, checkpoint and evaluator before comparing measurements.

### Transfer evaluation

In a fresh shell from the repository root:

```bash
cd transfer
export PYTHONPATH="$PWD"
python tools/test.py configs/codex_v5/AutoSeg3D_v5ab1_eval_scenenn.py /path/to/trained_checkpoint.pth
python tools/test.py configs/codex_v5/AutoSeg3D_v5ab1_eval_3rscan.py /path/to/trained_checkpoint.pth
```

For each baseline run use the corresponding `v5ab0` configuration and host checkpoint.

## Citation

```bibtex
@inproceedings{xie2027embodieddino,
  title = {{EmbodiedDINO}: Stabilizing Online {3D} Instance Segmentation
           with Dense Visual Representations},
  author = {Xie, Xinyi and Ge, Weifeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## Attribution

This implementation builds on AutoSeg3D and EmbodiedSAM. The [upstream MIT license](LICENSE) and existing copyright notices are preserved. Dataset, pretrained weight and third-party dependency terms apply separately.
