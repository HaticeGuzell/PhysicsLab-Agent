# Results: dev split

Episodes per method: Uniform 8, Random 8, Fisher (sequential) 8, PhysicsLab-Agent 8. Success = relative error <= 5%. Brackets: 95% bootstrap CI over episodes.

| Method | Median rel. error (%) | Success rate (%) | CI coverage (%) | Target met (%) | Measurements used |
|---|---|---|---|---|---|
| Uniform | 1.17 [0.21, 4.47] | 75 [50, 100] | 88 | 50 | 5.00 [2.75, 7.25] |
| Random | 3.55 [1.17, 7.01] | 70 [50, 90] | 92 | 45 | 5.83 [4.15, 7.38] |
| Fisher (sequential) | 1.22 [0.82, 3.78] | 100 [100, 100] | 88 | 100 | 5.00 [2.75, 7.25] |
| PhysicsLab-Agent | 1.71 [0.72, 4.06] | 88 [62, 100] | 100 | 50 | 4.88 [3.25, 6.50] |

## By system and noise level (success % / mean measurements)

| Method | rc low | rc medium | rc high | oscillator low | oscillator medium | oscillator high |
|---|---|---|---|---|---|---|
| Uniform | 100 / 2.0 | - | 50 / 8.0 | 100 / 2.0 | - | 50 / 8.0 |
| Random | 80 / 3.9 | - | 50 / 8.0 | 100 / 3.4 | - | 50 / 8.0 |
| Fisher (sequential) | 100 / 2.0 | - | 100 / 8.0 | 100 / 2.0 | - | 100 / 8.0 |
| PhysicsLab-Agent | 100 / 3.0 | - | 100 / 7.5 | 100 / 2.0 | - | 50 / 7.0 |

## Agent behaviour and cost (mean per episode)

| Method | LLM calls | Tool calls | Invalid requests | Format repairs | Reflections | Prompt tokens | Max prompt | Generated tokens | Wall time (s) | Agent stopped itself (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| PhysicsLab-Agent | 11.4 | 10.4 | 0.00 | 4.62 | 0.38 | 28,683 | 3,993 | 1,476 | 114 | 100 |

## Paired comparisons (Wilcoxon signed-rank, per episode)

| Agent | vs | Metric | Median difference (agent - other) | p-value | n |
|---|---|---|---|---|---|
| PhysicsLab-Agent | Uniform | rel_error | +0.82 pp | 0.461 | 8 |
| PhysicsLab-Agent | Uniform | n_used | +0.0 | 1 | 8 |
| PhysicsLab-Agent | Random | rel_error | -0.53 pp | 0.148 | 8 |
| PhysicsLab-Agent | Random | n_used | -1.0 | 0.156 | 8 |
| PhysicsLab-Agent | Fisher (sequential) | rel_error | -0.00 pp | 0.945 | 8 |
| PhysicsLab-Agent | Fisher (sequential) | n_used | +0.0 | 1 | 8 |
