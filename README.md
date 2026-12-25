# WM_MovingFL36_Diffusion_VideoPred

**Phase 2 item `Video_Prediction_Diffusion` - S-verification (works + converges on simple data) on Moving-FL36 (synthetic glyph video)**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| Video_Prediction_Diffusion | M04 prediction.world_dynamics | self_supervised (denoising) | from_scratch | pass | 0.431 mean over 10 seeds (range 0.392 - 0.463) |

## Method

Conditional DDPM (T=200, linear betas 1e-4..0.1, small U-Net) generates frame t+1 from frames t-1, t (passive objects); sampled with 50-step DDIM and compared with the true frame.

Paper: Ho et al., DDPM (arXiv:2006.11239); Song et al., DDIM (arXiv:2010.02502); conditional video prediction as in MCVD (Voleti et al. 2022, arXiv:2205.09853)

## Results (Moving-FL36 (FL36 object crops moving on a 64 x 64 canvas, 10 frames; 256 test sequences))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| wm_viddiff | 777 | pass | rollout_skill_vs_copy | 0.413 | 0.012 -> 0.004 | 1.67 | eval_skill=0.413, eval_mse_model=42.506, eval_mse_copy_last=72.420, steps=95276, peak_vram_gb=1.100, params=2709697 |
| wm_viddiff_s778 | 778 | pass | rollout_skill_vs_copy | 0.438 | 0.011 -> 0.004 | 1.67 | eval_skill=0.438, eval_mse_model=40.728, eval_mse_copy_last=72.420, steps=97688, peak_vram_gb=1.100, params=2709697 |
| wm_viddiff_s779 | 779 | pass | rollout_skill_vs_copy | 0.441 | 0.011 -> 0.004 | 1.67 | eval_skill=0.441, eval_mse_model=40.449, eval_mse_copy_last=72.420, steps=94854, peak_vram_gb=1.090, params=2709697 |
| wm_viddiff_s780 | 780 | pass | rollout_skill_vs_copy | 0.463 | 0.011 -> 0.004 | 1.67 | eval_skill=0.463, eval_mse_model=38.863, eval_mse_copy_last=72.420, steps=94424, peak_vram_gb=1.090, params=2709697 |
| wm_viddiff_s781 | 781 | pass | rollout_skill_vs_copy | 0.411 | 0.011 -> 0.005 | 1.67 | eval_skill=0.411, eval_mse_model=42.637, eval_mse_copy_last=72.420, steps=96499, peak_vram_gb=1.090, params=2709697 |
| wm_viddiff_s782 | 782 | pass | rollout_skill_vs_copy | 0.447 | 0.011 -> 0.004 | 1.67 | eval_skill=0.447, eval_mse_model=40.060, eval_mse_copy_last=72.420, steps=96563, peak_vram_gb=1.090, params=2709697 |
| wm_viddiff_s783 | 783 | pass | rollout_skill_vs_copy | 0.415 | 0.012 -> 0.004 | 1.67 | eval_skill=0.415, eval_mse_model=42.389, eval_mse_copy_last=72.420, steps=96329, peak_vram_gb=1.090, params=2709697 |
| wm_viddiff_s784 | 784 | pass | rollout_skill_vs_copy | 0.392 | 0.011 -> 0.004 | 1.67 | eval_skill=0.392, eval_mse_model=44.043, eval_mse_copy_last=72.420, steps=95095, peak_vram_gb=1.090, params=2709697 |
| wm_viddiff_s785 | 785 | pass | rollout_skill_vs_copy | 0.463 | 0.011 -> 0.004 | 1.67 | eval_skill=0.463, eval_mse_model=38.912, eval_mse_copy_last=72.420, steps=95016, peak_vram_gb=1.090, params=2709697 |
| wm_viddiff_s786 | 786 | pass | rollout_skill_vs_copy | 0.431 | 0.011 -> 0.004 | 1.67 | eval_skill=0.431, eval_mse_model=41.229, eval_mse_copy_last=72.420, steps=95260, peak_vram_gb=1.090, params=2709697 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| wm_viddiff_model.pth | wm_viddiff | `167933e9d0797a2105623b39afde7c971db218559c788ca5d75859a53137ff7e` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python wm_moving.py --model viddiff --name wm_viddiff --minutes 100
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
