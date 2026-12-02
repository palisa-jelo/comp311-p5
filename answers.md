# Lab 5 answers

Name: Nathaniel Stoner
Apple M5 Pro, 4 benchmark threads, ~4.3GiB avaliable, Python 3.11.9. 
No errors

## 1. Predictions

1. Tiny versus large inputs:
I believe that while the GPU may be worse on smaller datasets, maybe mariginally so, it will greatly outperform the CPU for large datasets.
2. Metric for an interactive chatbot versus many requests: 
If we are just talking about a chatbot with one person, a quick response time to this one person is the most important, while the case with many requests we may sacrifice how fast one person could get a response for a faster throughput so that all the requests could be completed faster.

## 2. Matrix multiplication

Source machine and backend: Local

| Matrix size | CPU complete (ms) | GPU resident (ms) | GPU complete (ms) | Complete-operation speedup |
|---|---:|---:|---:|---:|
| 64 × 64 | 0.001934 | 0.2004 | 0.5802 | 0.33% |
| 256 × 256 | 0.02561 | 0.2121 | 0.5994 | 4.27% |
| 1024 × 1024 | 1.2092 | 0.7790 | 1.4373 | 84.12% |

1. One speedup calculation and evidence from two sizes:
The 1024 speedup calculation is CPU/GPU = 1.2092/1.4373 = 0.8412. The advantage (or disadvantage in this case) does change with matrix size, with the GPU performing relatively better compared to the CPU as the matrix increases in size. See how it goes from ~4% in the 256 case to ~80%, having a 20x speedup improvement.

2. Why computation-only timing can mislead:
The setup overhead for the GPU can often be large compared to the CPU overhead, so it would need to be factored in as well for real performance instead of just looking at how fast a CPU vs. GPU computes.

## 3. CPU model inference

| Measurement (batch 1) | CPU result |
|---|---:|
| Model load time (s) | 0.6038 |
| Median request time for 32 new tokens (s) | 0.3787 |
| Median time to first token (ms) | 27.0251 |
| Generated-token throughput (tokens/s) | 84.4942 |

1. Why separate startup? When does startup matter?
Separating startup gives us a good idea for the performance on small workloads where it would matter more, versus larger workloads where the overall performance approaches just the computing time after load.
2. First-token time versus response completion time:
The completition time is the total time to complete all the work, while the fist-token time is more like the latency of the first operation when we traced the risc-v commands through different registers, with it taking some time for the results to start coming out.

## 4. CPU/GPU and batching

Source machine and backend: Local

| Device | Batch size | Median batch time (s) | Requests/s | Generated tokens/s |
|---|---:|---:|---:|---:|
| CPU | 1 | 0.3787 | 2.6404 | 84.4942 |
| GPU | 1 | 1.1083 | 0.9023 | 28.8724 |
| CPU | 4 | 0.9694 | 4.1264 | 132.0432 |
| GPU | 4 | 1.0639 | 3.7596 | 120.3088 |

GPU batch size and observed range (min–max seconds):
GPU batch size of 4: min = 1.0174, max = 1.0644

1. Speedup calculations for batches 1 and 4; which benefits more?

| | Batch size = 1 | Batch size = 4 |
|---|---:|---:|
| Tokens per batch | 32 | 128 |
| GPU speedup | 0.3787/1.1083 = 34.17% | 0.9694/1.0639 = 91.12% |

The batch size of 4 benefits more.

2. Why batch time divided by four is not a person's wait time:
The batch time divided by four gets the average for a batch of 4, but an individual person's request would have its own setup time instead of being run in a batch with 3 other people.

3. Recommendation for one interactive user versus many waiting requests, with measured evidence and a tradeoff:
Well based on my specific machine, the CPU has better performance in both cases because both 34.17% in the 1-batch case and 91.12% in the 4-batch case are under 100%. In the ideal world though:
(a) With one user, the CPU with a batch size of 1 would likely perform the best because one user would submit individual requests at a time instead of larger numbers that could easily be processed in batches.
(b) With a queue of requests waiting to be processed, we can take advantage of the GPU performing faster on batches. If we imagine the trend of speedup continues, going to a batch size larger than 4 could let us perform faster than the CPU, and batching becomes much easier as we have a queue of requests waiting.

## 5. Conclusion (150–200 words)

Respond to “We should move every computation to a GPU because GPUs are faster.”
Use one matrix and one model result, state a limitation and a condition under
which your conclusion could change, and connect to CPU time = IC × CPI × cycle
time. Explain why GHz alone is insufficient.

The idea that GPUs are faster is provably not true for all of the tests that I ran. The GPU was the closest to the CPU for the model tests with a batch size of 4, reaching 91% of the CPU's speed, but it was still slower. I general though, the tool chosen should be best suited for the job, and small data sets will often be faster on a CPU rather than the GPU. This is best seen in the 64x64 matrix model case, where the GPU's complete time was around half a milisecond while the CPU completed the same workload in under a hundredth of a milisecond. This is largely because the CPU completion time is a largely linear equation with a set CPI and clock cycle time, varying on just the instruction count. This is opposed to the GPU with a non-negligable setup time that can greatly slant the efficiency results.


## Attached evidence

List your summary CSVs, raw CSVs, metadata, and environment report. Identify any
provided data you used. Do not include weights, caches, or the Python venv.

The results used are taken from the following files, I didn't use any provided data:
environment.json, matmul-cpu.csv, matmul-gpu.csv, model-cpu.csv, model-gpu.csv