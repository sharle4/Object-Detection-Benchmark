"""One-stage detection family -- benchmark, data, MAP eval and profiling.

Public helpers:
- benchmark.benchmark_model, benchmark.ModuleBenchmark
- data_loader.load_profiling_data, data_loader.load_eval_data
- map_eval.run_map_evaluation
- pytorch_profiler.run_profile, pytorch_profiler.profile_tables
- nsight_profiler.profile_with_nsight (NVTX-annotated, wrap with `nsys`)
- tqdm_compat.tqdm  -- no-op shim when tqdm is missing
"""
