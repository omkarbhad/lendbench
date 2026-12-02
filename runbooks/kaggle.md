# Kaggle L4 runbook — GRPO on LendBench (UNRUN: build sandbox has no GPU)

Estimated wall time: ~3-4h on one L4 (Kaggle free tier) for 1.5B + LoRA r32,
n=8 rollouts × 12 tasks × 3 seeds at ~40 steps/seed.

1. `pip install -r requirements-train.txt` (trl, peft, transformers, bitsandbytes NOT needed on L4 fp16)
2. Package: `make data && make tasks` locally → upload `data/batches/batch-001/` + `tasks/` as dataset
3. Preflight (the 40% rule from train/configs/grpo_qwen.yaml): run
   `python3 scripts/rollout_stats.py` on the base model first; if <40% of groups
   contain a pass, swap in easier mid tasks before any training.
4. Train: `accelerate launch -m trl.grpo train/configs/grpo_qwen.yaml --seed $S` per seed
5. Eval: `python3 scripts/flake_check.py`-style run of held-out tasks, base vs trained.
Cost math: L4 free tier = 30h/week; this job ≤ 12h total across seeds → one Kaggle week.
