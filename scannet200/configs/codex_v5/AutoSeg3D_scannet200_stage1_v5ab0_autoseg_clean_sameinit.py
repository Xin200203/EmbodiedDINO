# Codex clean AutoSeg3D stage1 baseline under the same clean workspace/protocol.
# No v5 DINO injection, no dual-path query, no offline DINO pipeline.
_base_ = '../scannet200/AutoSeg3D_scannet200_stage1.py'

load_from = 'checkpoints/single_view.pth'
randomness = dict(seed=2050318485, deterministic=False)
work_dir = 'work_dirs/v5ab0_autoseg_clean_stage1_seed2050318485'
