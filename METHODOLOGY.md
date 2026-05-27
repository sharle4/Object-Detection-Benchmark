# Methodology

This HF-only bundle follows the common object-detection benchmarking protocol
while avoiding MMDetection/MMCV dependencies.

The final run must use a NVIDIA Tesla T4, COCO val2017, a reproducible 2000
image subset selected with seed 42, batch size 1, 50 warmup iterations and 1000
CUDA Event timed iterations.  CUDA Events are used for the latency metric
because CUDA work is asynchronous from the CPU; CPU wall time is also recorded
as a companion metric.

The Hugging Face RT-DETR models are instrumented with `torch.profiler` ranges
for forward, backbone, encoder, decoder, head and post-processing when those
submodules are exposed as `nn.Module`s.  The post-processing step is recorded
manually because it is often implemented in the image processor rather than as
a model submodule.  Backbone operation hooks collect Conv2d, normalization,
activation, Linear and attention-style module time where those modules are
visible.

`system_breakdown.csv` provides a best-effort estimate for GPU compute, memory
transfer, kernel launch overhead and CPU/Python cost.  It is based on
`torch.profiler` by default and can be strengthened by running
`benchmark/run_nvidia_profilers.sh` when Nsight Systems / Nsight Compute are
available in the environment.
