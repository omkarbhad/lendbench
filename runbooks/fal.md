# Fal.run cost math — GRPO alternative (UNRUN: needs GPU + account)

- fal has per-second H100/L40S pods. 1.5B LoRA GRPO, 3 seeds ≈ 1.5h/seed H100.
- At ~$2-3/h H100 → **$9-14 per full experiment** (check current pricing before run).
- Same preflight rule as kaggle.md; same artifacts written to results/.
- Why fal over Kaggle: no weekly quota cliff mid-training; checkpoint to HF hub.
