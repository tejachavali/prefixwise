# Cached share by agent harness: finding-the-right-fit

`python benchmarks/harnesses.py --dataset finding-the-right-fit`, Prefixwise 0.19.0.

- **Dataset:** [yixuanli97/finding-the-right-fit](https://huggingface.co/datasets/yixuanli97/finding-the-right-fit), revision `92ffbd7daf5ce7bc4b1e996e962a46ca52876820`, `results/task_level.tsv`, SHA-256 `83e9ad5c50cd71cd517bfe975ef8030babee49bfdadeba48eeee0952d1ca0b0d`
- **License:** CC BY-NC 4.0 (non-commercial; analysis only, not for training). The file is not in this repository; this record holds aggregates only.
- **Citation:** Li, Zhou, Teng, Yang, Deng, Lyu, Dong, Chen, An. Finding the Right Fit: Model-Harness Interactions across Agent Tasks. arXiv preprint arXiv:2610.00917, 2026 (https://arxiv.org/abs/2610.00917)
- **What the data is:** one scored run per task; models through OpenRouter, pinned to first-party providers; usage is each run's total (input including cached), not per model call; Claude Code and PI logs carry no system prompt.

**What this can and cannot say.** The file has each run's total input and cached tokens, not each model call's, and no prompts, so Prefixwise names no cause and gives no score here: only how much of each harness's input the provider served from its cache, on the same tasks with the same model. One run per task, so run-to-run spread is not measured; the models were called through OpenRouter, whose routing can itself cost cache hits; each harness is at the one version the dataset ran. Read a difference as what these runs showed, not as a ranking of the harnesses. openJiuwen cached 97% or more with every model: worth checking against how it counts cached tokens before reading that as a result.

Cached share: cached / input tokens, pooled over the runs (a long run weighs more), and the median of the runs' own shares. Uncached: input less cached tokens. Cost: the dataset's, at OpenRouter prices.

## Claude Opus 5

5 harnesses, compared on the 252 of 282 tasks every one of them ran with usage recorded.

| harness | version (dataset card) | runs | cached share | median run | uncached | cost | ALE-CLI | TUA-Bench | Terminal-Bench 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Claude Code | 2.1.251 | 252 | 80.8% | 92.6% | 218.0M | $1,025.25 | 93.8% | 95.2% | 72.0% |
| DSH | DeepSeek Harness 0.1.1-rc.2 | 252 | 62.9% | 59.9% | 478.8M | $1,126.82 | 61.4% | 59.0% | 64.0% |
| OpenHands | Software Agent SDK 1.44.1 | 252 | 70.8% | 62.5% | 443.1M | $1,159.40 | 67.6% | 64.3% | 72.9% |
| PI | 0.84.4 | 252 | 63.1% | 61.6% | 391.5M | $1,204.10 | 63.4% | 55.5% | 63.8% |
| openJiuwen | 0.1.18 | 252 | 97.2% | 94.8% | 40.6M | $1,343.61 | 96.6% | 95.5% | 97.7% |

Each pair on the tasks both ran (more tasks than above when a third harness lacks some):

| pair | tasks | cached share | median run | uncached | tasks each cached more of (ties) |
|---|---:|---:|---:|---:|---|
| Claude Code / DSH | 267 | 78.0% / 62.3% | 92.1% / 60.0% | 358.2M / 752.5M | 262 / 5 (0) |
| Claude Code / OpenHands | 271 | 81.4% / 70.3% | 92.4% / 62.7% | 251.3M / 540.1M | 233 / 38 (0) |
| Claude Code / PI | 276 | 78.3% / 61.8% | 92.1% / 61.4% | 385.8M / 673.5M | 272 / 4 (0) |
| Claude Code / openJiuwen | 281 | 78.5% / 97.4% | 92.1% / 95.2% | 388.7M / 55.4M | 82 / 199 (0) |
| DSH / OpenHands | 258 | 63.1% / 70.8% | 60.0% / 62.5% | 504.5M / 465.7M | 32 / 226 (0) |
| DSH / PI | 263 | 62.5% / 61.4% | 60.0% / 61.6% | 761.2M / 577.2M | 88 / 175 (0) |
| DSH / openJiuwen | 268 | 62.5% / 97.3% | 60.0% / 95.1% | 769.7M / 53.0M | 0 / 268 (0) |
| OpenHands / PI | 267 | 70.5% / 63.5% | 62.7% / 61.6% | 543.1M / 498.1M | 186 / 81 (0) |
| OpenHands / openJiuwen | 272 | 70.4% / 97.4% | 62.7% / 95.2% | 552.9M / 44.6M | 1 / 271 (0) |
| PI / openJiuwen | 277 | 61.9% / 97.5% | 61.5% / 95.2% | 678.7M / 54.9M | 0 / 277 (0) |

Left out of the comparison above: 30 tasks, for 30 runs without usable usage (by harness and benchmark):
- Claude Code, Terminal-Bench 4: 1 (no usage (0 input tokens))
- DSH, ALE-CLI: 11 (no usage (0 input tokens))
- DSH, Terminal-Bench 4: 3 (no usage (0 input tokens))
- OpenHands, ALE-CLI: 1 (no usage (0 input tokens))
- OpenHands, Terminal-Bench 4: 9 (no usage (0 input tokens))
- PI, ALE-CLI: 4 (no usage (0 input tokens))
- PI, Terminal-Bench 4: 1 (no usage (0 input tokens))

## DeepSeek V4 Pro

4 harnesses, compared on the 247 of 282 tasks every one of them ran with usage recorded.

| harness | version (dataset card) | runs | cached share | median run | uncached | cost | ALE-CLI | TUA-Bench | Terminal-Bench 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSH | DeepSeek Harness 0.1.1-rc.2 | 247 | 72.8% | 64.4% | 726.2M | $118.33 | 68.7% | 65.0% | 75.6% |
| OpenHands | Software Agent SDK 1.44.1 | 247 | 68.2% | 61.8% | 856.8M | $92.97 | 68.4% | 63.1% | 69.4% |
| PI | 0.84.4 | 247 | 67.1% | 64.6% | 704.0M | $106.66 | 67.9% | 62.1% | 67.8% |
| openJiuwen | 0.1.18 | 247 | 98.7% | 95.9% | 29.3M | $149.77 | 97.9% | 97.0% | 99.5% |

Each pair on the tasks both ran (more tasks than above when a third harness lacks some):

| pair | tasks | cached share | median run | uncached | tasks each cached more of (ties) |
|---|---:|---:|---:|---:|---|
| DSH / OpenHands | 253 | 72.9% / 68.5% | 64.5% / 62.0% | 746.6M / 881.0M | 182 / 71 (0) |
| DSH / PI | 252 | 74.1% / 67.9% | 64.5% / 64.7% | 793.7M / 748.9M | 111 / 141 (0) |
| DSH / openJiuwen | 258 | 74.2% / 98.8% | 64.6% / 96.3% | 814.2M / 30.8M | 0 / 258 (0) |
| OpenHands / PI | 269 | 68.7% / 67.7% | 62.0% / 64.7% | 954.2M / 777.5M | 78 / 191 (0) |
| OpenHands / openJiuwen | 277 | 68.8% / 98.8% | 62.3% / 96.2% | 1,024.2M / 34.0M | 0 / 277 (0) |
| PI / openJiuwen | 274 | 68.3% / 98.8% | 64.8% / 96.2% | 822.4M / 33.6M | 0 / 274 (0) |

Left out of the comparison above: 35 tasks, for 37 runs without usable usage (by harness and benchmark):
- DSH, ALE-CLI: 14 (no usage (0 input tokens))
- DSH, TUA-Bench: 8 (no usage (0 input tokens))
- DSH, Terminal-Bench 4: 2 (no usage (0 input tokens))
- OpenHands, Terminal-Bench 4: 5 (no usage (0 input tokens))
- PI, ALE-CLI: 3 (no usage (0 input tokens))
- PI, TUA-Bench: 1 (no usage (0 input tokens))
- PI, Terminal-Bench 4: 4 (no usage (0 input tokens))

## GLM-5.3

4 harnesses, compared on the 269 of 282 tasks every one of them ran with usage recorded.

| harness | version (dataset card) | runs | cached share | median run | uncached | cost | ALE-CLI | TUA-Bench | Terminal-Bench 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSH | DeepSeek Harness 0.1.1-rc.2 | 269 | 68.0% | 59.3% | 899.4M | $626.92 | 66.4% | 61.0% | 69.4% |
| OpenHands | Software Agent SDK 1.44.1 | 269 | 67.6% | 56.9% | 929.9M | $625.12 | 65.6% | 61.0% | 69.1% |
| PI | 0.84.4 | 269 | 68.6% | 61.1% | 640.0M | $485.21 | 70.4% | 62.3% | 68.5% |
| openJiuwen | 0.1.18 | 269 | 97.7% | 94.2% | 64.5M | $889.82 | 95.8% | 96.1% | 98.2% |

Each pair on the tasks both ran (more tasks than above when a third harness lacks some):

| pair | tasks | cached share | median run | uncached | tasks each cached more of (ties) |
|---|---:|---:|---:|---:|---|
| DSH / OpenHands | 271 | 68.0% / 67.7% | 59.3% / 56.9% | 901.0M / 931.9M | 200 / 71 (0) |
| DSH / PI | 269 | 68.0% / 68.6% | 59.3% / 61.1% | 899.4M / 640.0M | 100 / 169 (0) |
| DSH / openJiuwen | 271 | 68.0% / 97.7% | 59.3% / 94.2% | 901.0M / 64.7M | 0 / 271 (0) |
| OpenHands / PI | 280 | 67.7% / 69.0% | 57.0% / 61.6% | 1,081.4M / 718.2M | 55 / 225 (0) |
| OpenHands / openJiuwen | 282 | 67.7% / 97.7% | 57.0% / 94.2% | 1,083.4M / 68.2M | 1 / 281 (0) |
| PI / openJiuwen | 280 | 69.0% / 97.7% | 61.6% / 94.2% | 718.2M / 68.0M | 2 / 278 (0) |

Left out of the comparison above: 13 tasks, for 13 runs without usable usage (by harness and benchmark):
- DSH, ALE-CLI: 9 (no usage (0 input tokens))
- DSH, Terminal-Bench 4: 2 (no usage (0 input tokens))
- PI, TUA-Bench: 1 (no usage (0 input tokens))
- PI, Terminal-Bench 4: 1 (no usage (0 input tokens))

## GPT-6 Astra

5 harnesses, compared on the 265 of 282 tasks every one of them ran with usage recorded.

| harness | version (dataset card) | runs | cached share | median run | uncached | cost | ALE-CLI | TUA-Bench | Terminal-Bench 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Codex | 0.150.1 | 265 | 70.1% | 83.0% | 140.5M | $662.63 (148 of 265 runs priced: not comparable) | 57.1% | 91.0% | 95.8% |
| DSH | DeepSeek Harness 0.1.1-rc.2 | 265 | 52.8% | 47.1% | 1,004.9M | $1,913.37 | 52.2% | 49.7% | 53.4% |
| OpenHands | Software Agent SDK 1.44.1 | 265 | 54.4% | 48.0% | 232.8M | $614.39 | 53.1% | 49.5% | 56.4% |
| PI | 0.84.4 | 265 | 56.5% | 50.3% | 193.6M | $560.69 | 56.0% | 50.5% | 57.7% |
| openJiuwen | 0.1.18 | 265 | 97.5% | 93.0% | 16.3M | $1,153.95 | 97.2% | 95.6% | 98.1% |

Each pair on the tasks both ran (more tasks than above when a third harness lacks some):

| pair | tasks | cached share | median run | uncached | tasks each cached more of (ties) |
|---|---:|---:|---:|---:|---|
| Codex / DSH | 267 | 70.0% / 52.8% | 83.0% / 47.1% | 141.6M / 1,025.6M | 264 / 3 (0) |
| Codex / OpenHands | 280 | 68.7% / 54.4% | 82.8% / 48.3% | 175.3M / 267.0M | 274 / 6 (0) |
| Codex / PI | 280 | 68.6% / 56.5% | 82.5% / 50.6% | 176.3M / 223.3M | 254 / 26 (0) |
| Codex / openJiuwen | 281 | 68.6% / 97.6% | 82.7% / 93.5% | 176.4M / 18.5M | 28 / 253 (0) |
| DSH / OpenHands | 267 | 53.1% / 54.5% | 47.1% / 48.1% | 1,065.6M / 237.5M | 116 / 150 (1) |
| DSH / PI | 266 | 52.8% / 56.5% | 47.1% / 50.3% | 1,019.9M / 194.8M | 71 / 194 (1) |
| DSH / openJiuwen | 268 | 53.1% / 97.5% | 47.1% / 93.0% | 1,080.7M / 16.8M | 0 / 268 (0) |
| OpenHands / PI | 279 | 54.4% / 56.5% | 48.3% / 50.5% | 266.4M / 222.1M | 84 / 194 (1) |
| OpenHands / openJiuwen | 281 | 54.5% / 97.6% | 48.4% / 93.5% | 271.1M / 18.5M | 0 / 281 (0) |
| PI / openJiuwen | 280 | 56.5% / 97.6% | 50.6% / 93.5% | 223.3M / 18.4M | 0 / 280 (0) |

Left out of the comparison above: 17 tasks, for 18 runs without usable usage (by harness and benchmark):
- Codex, Terminal-Bench 4: 1 (no usage (empty cells))
- DSH, ALE-CLI: 9 (no usage (0 input tokens))
- DSH, Terminal-Bench 4: 5 (no usage (0 input tokens))
- OpenHands, ALE-CLI: 1 (no usage (0 input tokens))
- PI, Terminal-Bench 4: 2 (no usage (0 input tokens))

## Kimi K3

4 harnesses, compared on the 260 of 282 tasks every one of them ran with usage recorded.

| harness | version (dataset card) | runs | cached share | median run | uncached | cost | ALE-CLI | TUA-Bench | Terminal-Bench 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSH | DeepSeek Harness 0.1.1-rc.2 | 260 | 65.6% | 51.6% | 597.4M | $602.23 | 57.8% | 52.9% | 68.1% |
| OpenHands | Software Agent SDK 1.44.1 | 260 | 62.1% | 52.4% | 681.0M | $547.92 | 58.5% | 54.9% | 63.7% |
| PI | 0.84.4 | 260 | 64.1% | 54.3% | 664.6M | $556.60 | 63.9% | 54.8% | 64.4% |
| openJiuwen | 0.1.18 | 260 | 97.4% | 93.3% | 48.0M | $888.12 | 96.9% | 94.3% | 97.7% |

Each pair on the tasks both ran (more tasks than above when a third harness lacks some):

| pair | tasks | cached share | median run | uncached | tasks each cached more of (ties) |
|---|---:|---:|---:|---:|---|
| DSH / OpenHands | 264 | 66.4% / 63.8% | 51.6% / 52.4% | 625.0M / 704.6M | 105 / 159 (0) |
| DSH / PI | 261 | 65.6% / 64.1% | 51.6% / 54.3% | 601.1M / 671.4M | 105 / 156 (0) |
| DSH / openJiuwen | 265 | 66.4% / 97.5% | 51.6% / 93.3% | 628.7M / 48.8M | 1 / 264 (0) |
| OpenHands / PI | 277 | 64.8% / 65.4% | 52.5% / 54.5% | 849.7M / 767.7M | 118 / 159 (0) |
| OpenHands / openJiuwen | 281 | 65.9% / 97.5% | 52.5% / 93.6% | 873.2M / 53.9M | 1 / 280 (0) |
| PI / openJiuwen | 278 | 65.4% / 97.5% | 54.5% / 93.6% | 774.5M / 53.7M | 0 / 278 (0) |

Left out of the comparison above: 22 tasks, for 22 runs without usable usage (by harness and benchmark):
- DSH, ALE-CLI: 11 (no usage (0 input tokens))
- DSH, Terminal-Bench 4: 6 (no usage (0 input tokens))
- OpenHands, ALE-CLI: 1 (no usage (0 input tokens))
- PI, ALE-CLI: 2 (no usage (0 input tokens))
- PI, Terminal-Bench 4: 2 (no usage (0 input tokens))
