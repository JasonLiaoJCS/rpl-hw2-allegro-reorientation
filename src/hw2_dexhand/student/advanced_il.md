# Advanced imitation-learning experiments

The models added here are for experiments and the report only. All scores come from the official CPU evaluator.

## Scope

The basic experiments below all have results. Ball warm start, frozen normalisation and an actor step-size limit each ran with two training seeds. There are also evaluation records for the DAgger/PPO comparison at 65,536 and 262,144 demonstration samples, the longer single-ball demonstration-assisted PPO, the single-ball BCO pilot and the multi-object capacity comparison. Methods and scores are in [Section 6 of the report](../../../report.md#6-advanced-challenge-imitation-learning).

| Follow-up question | Status | Reason |
|---|---|---|
| Use PPO rollouts as start states, as an extra control for H1 | Not run | The rule fixed in advance added it only if the human start states passed the five-seed comparison; neither H1 nor H1-v3 passed. |
| Apply the same human-demonstration method to a harder task | Not run | This round was fixed to `so3_absolute/ball`; the three-expert DAgger multi-object experiment uses simulated experts. |
| More human demonstrations | Not run | This round was fixed to the 42 demonstrations that passed reconstruction and quality checks. |
| A reward that directly tracks the human ball trajectory | Not run | In this round, human data enters PPO only through start states or a style reward on consecutive states. |

## Three-expert DAgger

Ball v3, cube v2 and cylinder v3 each collect data in their own P1 SO(3) cell. Each teacher gives the 16-D action from its full observation. The student sees only the shared 109-D prefix: three frames of joint positions [0:48], three frames of joint targets [48:96], three frames of object position [96:105] and the relative goal quaternion [105:109]. A same-state CPU test compares the real official multi group with this projection value by value. The object identity is used only to choose the teacher; neither the student's tensors nor the data rows contain an object label.

We use 8 rounds × 256 steps × 32 environments, 65,536 samples per object, 196,608 in total. In each round the three objects are collected with the same student from the previous round, merged, renumbered by episode and added to the earlier rounds. The probability of teacher intervention falls linearly from 1 to 0. Data is split by episode, with at most 30 epochs per round; the final checkpoint is evaluated on the five frozen official seeds. The three teachers' ancestry used 449,740,800 samples in total. We list this next to the new samples of this run, so the trained teachers are not counted as free.

```bash
hw2py -m hw2_dexhand.student.multi_dagger --student-config configs/selected/p2_v3.yaml --output runs/reproduction/il_multi_so3 --device cpu --seed 1
hw2 eval multi/so3_absolute runs/reproduction/il_multi_so3/round_007/best.pt --config configs/selected/p2_v3.yaml --seed 0 --out outputs/il_multi_so3_seed0.json
```

`hw2py` is the same UniLab Python entry point as in the [GPU training notes](gpu_training/commands.md). This DAgger job collects and fits with CPU MuJoCo.

The multi-object GIF in Section 6.8 of the report uses 4× data and training seed 1 (`ilc_multi_raw4x_1647_s1`). This recipe is the command above with 1,024 collection steps per round:

```bash
hw2py -m hw2_dexhand.student.multi_dagger --student-config configs/selected/p2_v3.yaml \
  --output runs/reproduction/il_multi_so3_raw4x_s1 --seed 1 --rounds 8 \
  --steps 1024 --num-envs 32 --epochs 30 --threads 8 --action-target raw
hw2 eval multi/so3_absolute models/il_multi_so3_raw4x_s1.pt \
  --config configs/selected/p2_v3.yaml --device cpu --seed 0 --out outputs/il_multi_raw4x_seed0.json
```

The model SHA-256 in the [multi-object demo record](../../../evaluations/research_20261110/il_multi_so3_raw4x_s1_demo_300.json) was checked: `ca059ae854099de204a4de0dce0521c196b842ce9c4454ce543127c0d39f49d2`. The shipped `configs/selected/p2_v3.yaml` is byte-identical to the config saved by that run, SHA-256 `63302de4859a30dab9630ef88987e81da811f09f274fc19004eca56b74fb0124`. The weights of the third training seed with 8× data are kept only locally. The [per-episode evaluation data](../../../evaluations/research_20261110/il_multi_so3_raw8x_s3_eval.json) can be used to recompute each seed's worst-object score and compare it with the [five-seed summary](../../../evaluations/research_20261110/il_followup_305.json).

## Initialising PPO from DAgger weights

Each of the two groups runs seeds 1 and 2. Each run is 1024 environments × 24 steps × 300 iterations, planned at 7,372,800 new samples. For each seed, the warm-start group loads the 65,536-sample raw DAgger checkpoint of the same seed; the control group starts from random weights. Both use the same P1 config and MuJoCo Warp training, an initial exploration standard deviation of 0.25, critic-only training for the first 10 updates and ordinary PPO afterwards. No BC auxiliary loss is added, so this first compares only the effect of initialisation.

After loading, the warm start checks the actor and observation normalisation tensor by tensor; the exploration noise is reset only after this check. The PPO critic, optimiser and logger are built from scratch. The learning curves use official CPU evaluations at seed 0 of model_0, 50, 100, 150, 200, 250 and 299, with the new samples actually stored in each checkpoint on the x-axis rather than the iteration number. The final model_299 is also evaluated on seeds 100, 200, 300 and 400. We compare the sample range at which each group was verified to reach the frozen expert's mean of 14.578125; a group that never reaches it is recorded as beyond this budget. The report lists the expert and DAgger cost of the warm start separately.

```bash
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train so3_absolute/ball --config configs/selected/il_ball_v2_dagger_raw.yaml env.sim_dt=0.0025 algo.num_envs=1024 algo.num_steps_per_env=24 algo.max_iterations=300 algo.save_interval=50 algo.seed=1 algo.algorithm.class_name=hw2_dexhand.student.warm_ppo:WarmStartPPO algo.algorithm.warmup_iterations=10 algo.algorithm.initial_std=0.25 algo.algorithm.imitation_checkpoint=models/il_ball_v2_dagger_raw_s1.pt training.log_dir=runs/reproduction/il_warm_ppo_s1
```

The same command without `algo.algorithm.imitation_checkpoint` is the from-scratch control; use a different output directory. Seed 2 uses `round_007/best.pt` of the earlier 65,536-sample raw DAgger seed 2, checked against its recorded checkpoint SHA.

Both paired groups reset the exploration standard deviation to 0.25, because that step sits outside the weight-loading branch. A further from-scratch control with standard PPO runs two training seeds with the same number of environments, iterations and official evaluation, keeping the standard PPO class's exploration settings and its immediate actor updates. This control tells us how the warm-up and the lower exploration noise affect learning from scratch.

A diagnostic version of the warm start saved every iteration for the first 21, so we could compare model_9 (the last critic-only update) with model_10, 11, 14 and 20 after unfreezing. The diagnosis showed that the observation-normalisation statistics changed quickly after unfreezing, so we added `algo.algorithm.freeze_imitation_normalizer=true` to keep the imitation model's observation normalisation. Both training seeds were re-run with the original 300-iteration budget; the MLP, exploration distribution and critic update as in the original recipe. This group tests whether normalisation drift causes the drop in performance.

On a fixed set of 2,048 training observations, with the checkpoint before unfreezing as reference, the first PPO update gives a mean KL of 4.38 when only the actor normalisation is swapped, 379.31 when only the network weights and exploration parameters are swapped, and 361.29 for the full update. These are diagnostic values for checkpoints on fixed data, not the KL defined inside PPO rollout minibatches. The second fix keeps the normaliser frozen and also limits the actor step size with `algo.algorithm.actor_learning_rate_cap=0.000003`; the critic keeps the original recipe. Two seeds with the same budget and official evaluation check whether this preserves the behaviour.

### Keeping the warm-start behaviour with a demonstration loss

Before the actor is unfrozen, model_9 averages 13.9375 goals on official seed 0; after the first PPO update, model_10 drops to 4.046875. This experiment borrows DAPG's idea of lowering the demonstration weight as training goes on. For every PPO minibatch, 256 samples are drawn at random from the same seed's 65,536-sample DAgger training data, and the actor's deterministic output is regressed onto the raw action labels. The two gradients are summed before PPO's usual gradient clipping. The DAPG paper uses the log-probability of the demonstrated actions; here we keep the action MSE used to train the student. [Rajeswaran et al., 2018](https://arxiv.org/abs/1709.10087)

The first 10 iterations update only the critic. After the actor is unfrozen, the j-th PPO iteration that updates the actor uses the coefficient 0.99^j for all of its minibatches, starting at j=0. The coefficient halves around the 70th such iteration, so the demonstrations constrain the policy early and PPO feedback weighs more later. The initial exploration standard deviation of 0.25, the original adaptive learning rate and the trainable observation normalisation are kept, with the original warm-start group as the paired control. Before training we check the SHA-256 of the demonstration file against the DAgger checkpoint's fitting record, and resumed checkpoints keep the sampler state.

Use the same command, seeds and 300-iteration budget as the warm-start experiment, change the algorithm class to `hw2_dexhand.student.demo_ppo:DemonstrationPPO`, and add `algo.algorithm.demonstration_dataset=runs/research/ilv2_s1_dag/round_007/aggregate.pt`, `algo.algorithm.bc_seed=1` and a separate output directory. Seed 2 also switches to seed 2's weights and data. Checkpoints every 50 iterations are evaluated on the same official seed 0, and the final one on five seeds for the mean and the lowest score.

Repeating 64 demonstration forward passes in training mode leaves the normalisation mean, standard deviation, variance and count unchanged value by value; a control that calls `update_normalization` explicitly adds 256 to the count. In the real checkpoints of both data sizes and both seeds, only online rollouts are added after unfreezing. [Audit record](../../../evaluations/research_20261110/demo_normalizer_296.json)

The longer single-ball run starts from the 262,144-sample student with the same 1,024×24 setup. Each of the two seeds runs 1,000 iterations, 24,576,000 new samples. `algo.algorithm.bc_decay` is set to 0.997 so the demonstration coefficient falls over the longer schedule. This run changes both the training budget and the decay schedule, so it is compared together with the original 262,144-sample student and the 300-iteration fine-tuning.

## 262,144-sample raw DAgger baseline

The ball v2 expert and the student network are the same as before, with 8 rounds × 1024 steps × 32 environments. Training seeds 1 and 2 are each evaluated on five official seeds. It sits next to the 65,536-sample raw DAgger so the effect of data size can be read; a clipped model is not counted as a repeat of raw.

The three-expert merge is also compared with `--action-target clipped`, the action labels the integrating controller actually applies. The raw baseline keeps the original collection size, seeds, network and evaluation. For each of the three experts, about 72% to 79% of the action values fall outside ±1, and the cylinder's share is slightly higher than the ball's, so the ball's failures cannot be blamed on out-of-range labels alone; this group tests directly what shrinking the label scale does.

## Single-ball observation-only imitation and multi-object capacity

`hw2_dexhand.student.bco` reads two continuous single-policy rollouts produced by `distill collect`. One is a from-scratch PPO student with actions, used to fit the inverse dynamics; the other is the expert. The inverse model's input excludes the joint commands and relative goal of both observations. It uses its own episode-level train/validation split; the expert's actions are used only to check the inverse model and to build a true-action reference. Each of the two outputs has a `best.pt` that the official CPU evaluator can load. [BCO pilot evidence](../../../evaluations/research_20261110/bco_ball_pilot_300.json)

`hw2_dexhand.student.multi_capacity` reads the accumulated two-seed data of the raw 4× runs and fits from scratch with the same episode split, 45 epochs, batch size 2,048 and learning rate 0.0003. The control keeps 512–256–128 and the wider model uses 1,024–512–256. Both keep the 109-D observation and 16-D action and save their own evaluation overlays. This offline comparison tests capacity on the same data, separately from the usual DAgger loop that updates and collects again each round.
