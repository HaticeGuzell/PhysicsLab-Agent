# Results: test split

Episodes per method: Uniform 30, Random 30, Fisher (sequential) 30, PhysicsLab-Agent 30, Agent w/o planning 30, Agent w/o uncertainty 30. Success = relative error <= 5%. Brackets: 95% bootstrap CI over episodes.

| Method | Median rel. error (%) | Success rate (%) | CI coverage (%) | Target met (%) | Measurements used |
|---|---|---|---|---|---|
| Uniform | 2.38 [1.12, 3.21] | 80 [63, 93] | 93 | 50 | 5.53 [4.57, 6.50] |
| Random | 2.83 [1.96, 4.63] | 81 [71, 89] | 95 | 40 | 6.23 [5.35, 6.99] |
| Fisher (sequential) | 1.41 [0.88, 2.39] | 93 [83, 100] | 87 | 100 | 4.43 [3.47, 5.43] |
| PhysicsLab-Agent | 1.67 [0.65, 2.68] | 90 [77, 100] | 93 | 47 | 5.03 [4.17, 5.87] |
| Agent w/o planning | 2.19 [1.47, 7.22] | 63 [47, 80] | 90 | 33 | 7.27 [6.70, 7.73] |
| Agent w/o uncertainty | 1.84 [1.17, 3.23] | 87 [73, 97] | 97 | 40 | 6.67 [6.10, 7.17] |

## By system and noise level (success % / mean measurements)

| Method | rc low | rc medium | rc high | oscillator low | oscillator medium | oscillator high |
|---|---|---|---|---|---|---|
| Uniform | 80 / 3.2 | 80 / 7.0 | 40 / 8.0 | 100 / 2.0 | 80 / 5.0 | 100 / 8.0 |
| Random | 96 / 3.5 | 80 / 7.2 | 60 / 8.0 | 96 / 2.9 | 88 / 7.8 | 64 / 8.0 |
| Fisher (sequential) | 100 / 2.0 | 100 / 3.4 | 80 / 8.0 | 100 / 2.0 | 100 / 3.2 | 80 / 8.0 |
| PhysicsLab-Agent | 100 / 2.8 | 100 / 6.2 | 40 / 7.4 | 100 / 2.0 | 100 / 4.6 | 100 / 7.2 |
| Agent w/o planning | 40 / 6.0 | 40 / 7.2 | 20 / 7.2 | 100 / 8.0 | 80 / 7.8 | 100 / 7.4 |
| Agent w/o uncertainty | 100 / 7.2 | 100 / 7.0 | 40 / 7.6 | 100 / 6.2 | 100 / 5.8 | 80 / 6.2 |

## Agent behaviour and cost (mean per episode)

| Method | LLM calls | Tool calls | Invalid requests | Format repairs | Reflections | Prompt tokens | Max prompt | Generated tokens | Wall time (s) | Agent stopped itself (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| PhysicsLab-Agent | 11.9 | 10.9 | 0.07 | 3.60 | 0.43 | 30,716 | 4,141 | 1,585 | 122 | 100 |
| Agent w/o planning | 12.4 | 12.4 | 0.07 | 0.00 | 0.37 | 27,410 | 3,550 | 1,063 | 90 | 100 |
| Agent w/o uncertainty | 17.2 | 16.2 | 0.00 | 0.63 | 0.53 | 41,668 | 3,448 | 2,043 | 161 | 93 |

## Paired comparisons (Wilcoxon signed-rank, per episode)

| Agent | vs | Metric | Median difference (agent - other) | p-value | n |
|---|---|---|---|---|---|
| PhysicsLab-Agent | Uniform | rel_error | -0.78 pp | 0.00871 | 30 |
| PhysicsLab-Agent | Uniform | n_used | +0.0 | 0.151 | 30 |
| PhysicsLab-Agent | Random | rel_error | -0.88 pp | 0.000505 | 30 |
| PhysicsLab-Agent | Random | n_used | -1.0 | 0.000279 | 30 |
| PhysicsLab-Agent | Fisher (sequential) | rel_error | +0.05 pp | 0.919 | 30 |
| PhysicsLab-Agent | Fisher (sequential) | n_used | +0.0 | 0.151 | 30 |
| Agent w/o planning | Uniform | rel_error | +0.80 pp | 0.0636 | 30 |
| Agent w/o planning | Uniform | n_used | +0.0 | 0.00914 | 30 |
| Agent w/o planning | Random | rel_error | +0.15 pp | 0.221 | 30 |
| Agent w/o planning | Random | n_used | +0.0 | 0.0876 | 30 |
| Agent w/o planning | Fisher (sequential) | rel_error | +0.60 pp | 0.0145 | 30 |
| Agent w/o planning | Fisher (sequential) | n_used | +4.0 | 0.000217 | 30 |
| Agent w/o planning | PhysicsLab-Agent | rel_error | +1.41 pp | 0.00134 | 30 |
| Agent w/o planning | PhysicsLab-Agent | n_used | +1.0 | 0.000669 | 30 |
| Agent w/o uncertainty | Uniform | rel_error | -0.24 pp | 0.452 | 30 |
| Agent w/o uncertainty | Uniform | n_used | +0.0 | 0.0805 | 30 |
| Agent w/o uncertainty | Random | rel_error | -0.81 pp | 0.00619 | 30 |
| Agent w/o uncertainty | Random | n_used | +0.0 | 0.82 | 30 |
| Agent w/o uncertainty | Fisher (sequential) | rel_error | +0.23 pp | 0.271 | 30 |
| Agent w/o uncertainty | Fisher (sequential) | n_used | +2.5 | 0.000804 | 30 |
| Agent w/o uncertainty | PhysicsLab-Agent | rel_error | +0.48 pp | 0.0155 | 30 |
| Agent w/o uncertainty | PhysicsLab-Agent | n_used | +1.0 | 0.00115 | 30 |
