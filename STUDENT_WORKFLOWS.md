# Reproduce and evaluate HW2

Use Linux or WSL 2. Keep this repository and UniLab as sibling checkouts. Install [UniLab v1.5.2 and this task package](README.md#1-setup), then run the commands below from this repository root.

```bash
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync hw2 cells
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync hw2 grade submission.yaml --device cpu --out-dir reports
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync python scripts/run_tests.py
```

`submission.yaml` names the five graded checkpoints and their overlays. The three grasp caches are included in the checkout. To rebuild missing caches, run `hw2 make-caches` through the same UniLab environment.

To evaluate one checkpoint with the official CPU evaluator, use its corresponding overlay. This example is the submitted P1 ball model.

```bash
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync hw2 eval so3_absolute/ball \
  models/p1_ball_v3.pt --config configs/selected/p1_ball_v3.yaml \
  --device cpu --seed 0 --out reports/p1_ball_seed0.json
```

The [training recipes](src/hw2_dexhand/student/gpu_training/commands.md) document the CPU and GPU runs. See [test instructions](tests/README.md) for targeted tests and the [report](report.md) for the evaluation protocol and videos.
