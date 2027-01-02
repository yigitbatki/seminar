# Results

All numbers come from my runs in simulation (MuJoCo `franka_sim`, Colab L4/A100 GPUs), evaluated on
100 fixed test episodes per run with the policy alone (no expert help, sampled actions).
Success intervals in `[ ]` are Wilson 95% intervals over the 100 episodes; `±` is the standard
deviation over seeds; differences between methods use a 95% Welch t interval over seeds.
"Steps" is the mean length of the successful episodes (the scripted expert needs about 60 steps on
the cube and 35 on the peg). "To 80%" is the number of online env steps until the policy alone first
succeeded in 80% of the last 20 training episodes.

The tables are produced by `report/report_analysis.py` (run through `report/Report_analysis_colab.ipynb`)
from the runs' `results.json`, `settings.json` and `logs/episodes.csv`. The figures in `figures/` are
copies of its output.

![The two tasks](figures/tasks.png)

## 1. Main comparison (same task, expert, takeover rate, online budget, test episodes)

| Task | Method | Seeds | Success (%) | Steps | To 80% |
|---|---|---|---|---|---|
| Cube | HIL-SERL (20 demos, takeovers in ~20% of episodes, 30k online steps) | 3 | 87.7 ± 11.7 (90 / 75 / 98) | 33.5 | 11.1k |
| Cube | HIL-ConRFT (20k offline Cal-ConRFT steps, then 30k online) | 3 | 96.3 ± 1.5 (98 / 96 / 95) | 33.2 | 14.8k |
| Cube | ConRFT offline only, BC (SFT) | 3 | 14.3 ± 8.7 | 68.9 | – |
| Cube | ConRFT offline only, Cal-QL + BC | 3 | 9.0 ± 3.5 | 70.2 | – |
| Peg | HIL-SERL (50k online steps) | 2 | 100 ± 0 | 28.3 | 5.9k |
| Peg | HIL-ConRFT (20k offline + 50k online) | 2 | 98.5 ± 2.1 (97 / 100) | 28.5 | 4.9k |
| Peg | ConRFT offline only, Cal-QL + BC | 2 | 5.5 ± 0.7 (5 / 6) | 33.9 | – |

HIL-ConRFT minus HIL-SERL: cube +8.7 points [−19.7, 37.0] (3 seeds each), peg −1.5 [−20.6, 17.6] (2 seeds each); neither is conclusive.

![Cube learning curves](figures/cube_learning.png)
![Peg learning curves](figures/peg_learning.png)

## 2. Same short training budget (from the same runs)

Policy-alone training success (last 20 episodes without a takeover), cube, mean of 3 seeds:

| Online env steps | 5k | 7.5k | 10k | 12.5k | 15k | 20k | 30k |
|---|---|---|---|---|---|---|---|
| HIL-SERL | 3 | 17 | 72 | 82 | 85 | 92 | 90 |
| HIL-ConRFT | 0 | 2 | 7 | 38 | 80 | 92 | 98 |
| Difference | −3 [−11, 4] | −15 [−57, 27] | −65 [−81, −49] | −43 [−69, −18] | −5 [−16, 6] | 0 [−12, 12] | +8 [−2, 19] |

Hours of compute to reach 80%, offline training included: 0.75 (HIL-SERL) vs 3.10 (ConRFT),
difference +2.35 h [2.05, 2.64]. On the peg ConRFT reached 80% slightly earlier in online steps
(4.9k vs 5.9k, 2 seeds each) and never collapsed, while HIL-SERL seed 42 (with and without takeovers) fell from 85% to 0% and recovered.

![Short budgets](figures/short_budgets.png)

## 3. Ablations of ConRFT (cube unless noted)

| Change to HIL-ConRFT | Seeds | Success (%) | Steps | Reading |
|---|---|---|---|---|
| none (reference) | 3 | 96.3 ± 1.5 | 33.2 | |
| no RL: HG-DAgger on demos + takeovers | 3 | 25.7 ± 8.7 (28 / 33 / 16) | 71.5 | RL − HG-DAgger +67.7 [49.8, 85.6]: conclusive |
| start from SFT instead of Cal-ConRFT | 3 | 93.3 ± 5.0 | 33.4 | +3.0 [−8.3, 14.3] for Cal-QL: no measurable benefit |
| Octo weights scrambled (no pretraining) | 2 | 32.0 ± 36.8 (58 / 6) | 59.9 | pretraining seems to matter for online learning; 2 seeds, interval includes 0 |
| no takeovers | 1 | 99 [95, 100] | 30.1 | no measurable benefit from takeovers (ceiling) |
| peg: online BC weight 0 instead of 0.1 | 2 | 99.0 ± 1.4 (100 / 98) | 27.7 | BC 0.1 − none −0.5 [−9.5, 8.5]; no collapse without the online BC term |
| peg: online BC weight 0.5 (the paper's value) instead of 0.1 | 1 | 99 [95, 100] | 29.1 | same as 0.1 |

A linear probe (`conrft-sim/octo_probe.py`, 1000 start states) reads the cube position off both
embeddings: median error 2.17 cm (pretrained Octo), 1.38 cm (scrambled), 15.28 cm (always guessing the centre).
The scrambled embedding varies about 19 times less between states, so part of the drop may come from
badly scaled inputs rather than missing knowledge.

![Ablations](figures/ablations.png)

## 4. Robustness of the finished policies (no retraining, success in %)

| Run | none | light | camera | floor | object colour | action noise | push | new start positions |
|---|---|---|---|---|---|---|---|---|
| ConRFT cube, mean of 3 | 96 | 8 | 95 | 1 | 29 | 94 | 72 | 59 |
| HIL-SERL cube, mean of 3 | 88 | 71 | 86 | 60 | 37 | 90 | 63 | 55 |
| ConRFT peg (seed 42) | 97 | 3 | 100 | 0 | 0 | 98 | 92 | 47 |
| HIL-SERL peg, mean of 2 | 100 | 93 | 100 | 98 | 5 | 100 | 100 | 92 |

The frozen pretrained Octo did not make ConRFT more robust: light and floor changes nearly break it in
all four ConRFT policies tested (three cube seeds, one peg seed). This is not a clean test of Octo alone, because image size, encoder and
training recipe differ between the two codebases.

![Robustness](figures/robustness.png)

## 5. When should the human step in? (HIL-SERL, harder peg task: hole anywhere in a 4x larger area, 5 demos)

| Help | Final success s42 / s43 / s44 | Env steps to 80%, mean | Steps controlled by the simulated human |
|---|---|---|---|
| none | 99 / 95 / 100 | 24,041 | 0 |
| at random times | 96 / 100 / 100 | 12,459 | 10,592 |
| when the robot is stuck (no progress for 10 steps) | 100 / 100 / 100 | 10,324 | 4,657 |

Help roughly halved the mean steps to 80%, but the seeds vary too much for a claim
(stuck − none −13.7k [−41.6k, 14.2k]). Helping only when stuck needed less than half the human steps
of random help (−5.9k [−9.2k, −2.7k]) at the same learning speed.

![Takeover timing](figures/takeover_timing.png)

## 6. Claims of the papers vs my simulation

| Claim | My simulation | Reproduced? |
|---|---|---|
| RL beats HG-DAgger with the same data (both papers) | +67.7 [49.8, 85.6] points, 3 seeds | yes |
| The learned policy is faster than the human (both papers) | 33 vs 60 steps (cube), 28 vs 35 (peg) | yes |
| ConRFT's online stage lifts a weak offline policy | 9 → 96% (cube, 3 seeds), 5.5 → 98.5% (peg, 2 seeds) | yes |
| Pretrained Octo features matter for ConRFT's online stage | scrambled 32% vs 97% (2 seeds: one learned late, one never) | suggested, not conclusive |
| ConRFT beats HIL-SERL at the same short budget (ConRFT: 96.3% vs 31.9%) | HIL-SERL ahead until ~15k steps, then level | no |
| Cal-QL pretraining is a better start than SFT (ConRFT) | +3.0 [−8.3, 14.3] points | not shown |
| The online BC term prevents collapse (ConRFT) | BC weight 0: 99%, no collapse below 20% (2 seeds; one dip to 50%, recovered) | not supported |
| Human corrections are needed (both papers) | no measurable effect on final success (ceiling) | not shown |

Side finding: the ConRFT paper gives an online BC weight of 0.5, while the authors' released training
script uses 0.1. My online ConRFT runs used 0.1, as in the released code, except one peg run at 0.5 (99%).
A second mismatch: the paper stores human takeovers only in the demo buffer, while the released code
(`train_conrft_octo.py` at `a779fde`) puts every transition in the online buffer and the takeover ones
in the demo buffer as well. My runs use the released code.

## Limits
- Simulation with two simple tasks and a scripted expert with noise instead of a human; the papers used
  a real Franka arm and human operators.
- 1–3 seeds per setting. Only the RL vs HG-DAgger comparison is conclusive over seeds.
- The cube task is near the ceiling, so small benefits (Cal-QL, takeovers) cannot show.
- Hours are GPU compute time in simulation and depend on the runtime, not robot time.
- The peg ConRFT comparisons have 2 seeds (BC weight 0.5: 1 seed).
