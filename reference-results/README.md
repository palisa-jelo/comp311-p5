# Paired CPU/GPU reference measurements

Both CSVs contain measured results from the same Apple M4 Pro, native macOS 15.6.1, Python 3.11.13, PyTorch 2.7.1, four CPU threads, and the MPS GPU backend. The model used Transformers 4.51.3. Each table combines the original CPU and MPS summaries and retains their run IDs. Use the CPU and MPS rows together for reference speedups.

For matrices, use `median_ms`. For inference, use `median_seconds` for the batch time and `min_seconds` and `max_seconds` for the trial range. Label these values as reference measurements in your answers.
