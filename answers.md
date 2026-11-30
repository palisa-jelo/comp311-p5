# Lab 5 answers

Name:
Environment (one line; example: Apple M4 Pro, 4 benchmark threads, about 14 GiB available, native macOS, Python 3.11.13, PyTorch 2.7.1, MPS.):
Measurement source (local paired results or reference dataset):
Any deviations/errors:

## 1. Predictions

1. Tiny versus large inputs:
2. Metric for an interactive chatbot versus many requests:

## 2. Matrix multiplication

Source machine and backend:

| Matrix size | CPU complete (ms) | GPU resident (ms) | GPU complete (ms) | Complete-operation speedup |
|---|---:|---:|---:|---:|
| 64 × 64 | | | | |
| 256 × 256 | | | | |
| 1024 × 1024 | | | | |

1. One speedup calculation and evidence from two sizes:
2. Why computation-only timing can mislead:

## 3. CPU model inference

| Measurement (batch 1) | CPU result |
|---|---:|
| Model load time (s) | |
| Median request time for 32 new tokens (s) | |
| Median time to first token (ms) | |
| Generated-token throughput (tokens/s) | |

1. Why separate startup? When does startup matter?
2. First-token time versus response completion time:

## 4. CPU/GPU and batching

Source machine and backend:

| Device | Batch size | Median batch time (s) | Requests/s | Generated tokens/s |
|---|---:|---:|---:|---:|
| CPU | 1 | | | |
| GPU | 1 | | | |
| CPU | 4 | | | |
| GPU | 4 | | | |

GPU batch size and observed range (min–max seconds):

1. Speedup calculations for batches 1 and 4; which benefits more?
2. Why batch time divided by four is not a person's wait time:
3. Recommendation for one interactive user versus many waiting requests, with measured evidence and a tradeoff:

## 5. Conclusion (150–200 words)

Respond to “We should move every computation to a GPU because GPUs are faster.”
Use one matrix and one model result, state a limitation and a condition under
which your conclusion could change, and connect to CPU time = IC × CPI × cycle
time. Explain why GHz alone is insufficient.

## Attached evidence

List your summary CSVs, raw CSVs, metadata, and environment report. Identify any
provided data you used. Do not include weights, caches, or the Python venv.
