# AI Usage History

I used two AI coding agents in this homework, Claude Code (Anthropic) and Codex (OpenAI).

## How I worked with the agents

I ran the project as its lead and used the agents as assistants. Most days I checked in several times: I asked for the latest official scores, what each running experiment was meant to improve, and whether it was still worth continuing. I questioned results that did not convince me, and I made the calls on direction, priorities and when to stop. From 11-10 I let Claude make the day-to-day experiment decisions within those limits, such as which run to queue next or whether a candidate passed a rule fixed in advance, and I reviewed the outcomes.

The agents did most of the hands-on implementation. Following the plans the agents and I agreed on, they wrote most of the code, ran the training and evaluation jobs on my machine, and drafted analyses and report text, which I read and sent back with comments. I also had the two agents review each other's work, because a second reviewer catches different mistakes.

Some ground rules I set at the start shaped the whole project:

- **Rules first.** Every model, config and line of the report had to meet the course rules; when the documents left a question open, I asked the TA.
- **Numbers and videos together.** A model counted as good only if it passed the official evaluation reliably across random seeds and its replays looked right.
- **Bold hypotheses, careful checks.** Try ideas freely, but give a promising setting enough training before replacing it, and keep a record of every failed attempt so it would not be repeated.
- **Margins, not just tiers.** I wanted wide margins over the thresholds and kept asking how to improve further, especially in imitation learning.

## 11-09 to 11-10: plan, rules and training setup

- **Research plan.** Early in the project I asked for a written research outline: a staged curriculum, reward ideas from the literature, and controlled comparisons instead of one-off runs. I discussed the agents' proposals with them and settled on a progress reward (after OpenAI et al., 2018), an asymmetric critic, and a cheap first screen on the yaw tasks.
- **Using my GPU.** My desktop has a strong GPU, so I asked to move as much computation onto it as possible, with a fast GPU check during training and the official CPU evaluator for every reported score. Training in MuJoCo Warp needed `noslip` removed from a copy of the assets. I asked the TA in the course's public Discord channel and relayed the written answer: allowed, under conditions (same-simulator baselines, files under `student/`, a clean CPU-only grade). I followed them.
- **P3 model selection.** In the same message I asked whether custom extreme scenarios could be used to choose between finished P3 models. The TA allowed it for evaluation and selection only, and that is how the submitted P3 model was chosen.
- **Seed overlap.** While reviewing robustness numbers, the agents found that consecutive evaluation seeds repeat 192 of 320 episodes. I had the evaluations switched to seeds spaced by 100 and the affected comparisons re-run.

## 11-10: questions that changed the scope

- **P2 only turned the object around one axis.** Watching the P2 video, I noticed the policy only rotated about the vertical axis and asked why, since the slides did not say so. The agents pointed to the cell names in the README (`yaw_absolute`). I decided that once the graded work was done, P2 and P3 would also be trained on full 3-D goals and reported separately (Section 7).
- **What counts as imitation learning.** I asked whether P3's teacher–student setup already counts as imitation learning, whether the expert must be a person, and what the baseline should be. After the discussion I decided to wait until strong PPO experts were available, but marked imitation learning as required work with a PPO comparison.
- **P2 write-up.** I found the first explanation of how one policy handles three objects far too thin and asked for the method and evidence to be spelled out.

## 11-10 to 11-12: Problems 1–3

- **Cube.** When the agents reported the models as final, I asked why the cube was still on v2. They showed me every later cube attempt; none passed the replacement rule fixed in advance (a higher five-seed mean and a higher lowest seed), so v2 stayed.
- **P2 baseline.** Following the TA's conditions, the packaged recipe was trained in the same simulator with the same number of samples, and I asked for the comparison to be read from per-object numbers and failure videos together.
- **P3 analysis.** The README grades P3 on what the policy actually infers about the physics, and I insisted on measuring it rather than describing it. The agents built the tests. One of them showed that reading the true physics helped the RMA teacher by only 0.88 goals, which led to the asymmetric PPO design I submitted.
- **Detailed scores.** I asked for full score breakdowns, including how each baseline number was computed, before accepting any result.

## 11-12 to 11-13: imitation learning from my own hand

- **The idea.** I proposed learning from videos of my own demonstrations and asked whether it was feasible and how to do it step by step.
- **Preparation and recording (my own work).** I bought a tennis ball, bright tape for symbols and red dot stickers for my fingernails and wrist. I set up three phones on tripods (all HD, 60 fps), measured my hand, the ball, the printed checkerboard and each camera's position and tilt, and defined the recorded segments (direction and speed of each turn). I filmed the session together with three classmates, with calibration before and after, giving 55 clips per camera. The four of us share the footage; the processing described in the report was done for my submission only, not with my classmates.
- **Questions I raised about the pipeline.** I asked whether this is inverse RL or ordinary imitation learning, and why plain BC cannot learn from video. I asked whether my measurements and the red dots actually helped. I also pointed out that the robot hand is larger than mine, so placing the ball from my palm measurements should fail, as the first retargeting did; the agents confirmed that version 1 passed 0 of 5,737 states. I also questioned whether the kinematic retargeting enforced any physical interaction between the hand and the ball, and whether it could let them pass through each other; the agents confirmed it and measured the overlap, which became a limitation in the report. I also linked the "human-like" reward to GAIL, and asked for the whole design to be reviewed against published work.
- **Priorities.** On 11-13 I gave most of the remaining compute to imitation learning and computer vision.
- **Does imitation learning help?** I asked whether imitation learning helped at all and whether it converges faster than PPO from scratch. The answers separated the strong result with a simulated expert (a DAgger student that collected 0.18% as many new samples as the expert's training scored +0.06 goals against the expert, 95% interval −0.48 to +0.63) from the human-video experiments, where the five-seed test gave no clear improvement over PPO (+0.17 and −0.18 goals, both intervals spanning zero). I asked for both, with the earlier BC and DAgger results, to stay in the report.

## 11-13 to 11-14: video, audit and stopping

- **Arrow-key video.** I waited until the models were frozen, then ran the interactive tool, recorded the arrow-key demo myself (re-recording once) and uploaded it to YouTube as unlisted.
- **Requirements audit.** I asked for a check of everything the slides and README require, suggest, or ask students to try or analyse, and for each item to be done. Claude and Codex checked independently; the gaps they found were filled, for example a P3 baseline without adaptation and the full reward table.
- **Stop rule.** I set the rule for stopping: once every experiment the report needs was done and the margins were comfortable, stop all compute. On 11-14 that point was reached and the experiment queue was stopped.

## 11-14 to 11-22: report, my own review and final checks

- **Report.** I set how every part of the report should read: the problem and how I found it, the evidence, the ideas from papers or my own, the experiment design and ablations, what I changed, and the conclusion, with the physical preparation explained, and without tutorials on common tools. After reading the drafts I asked for a clearer, shorter version with the key points first, which is the submitted report.
- **My own review and edits.** I read the Chinese version of the report myself and edited it, cutting details I found unnecessary. I asked for the whole report to be written in the first person singular, since this is an individual assignment, and for imitation learning to be split clearly into two parts: learning from the Problem 1 PPO policies as experts, and learning from video of my own hand. I also checked again whether letting the critic read the physics parameters during training follows the rules: the README allows it as long as the submitted actor cannot read them.
- **Final check.** I asked for a last check that every submitted file can be parsed and run by the grader without problems. A fresh clone of `main`, installed in a new CPU-only environment without the GPU simulator, graded 15/15.
