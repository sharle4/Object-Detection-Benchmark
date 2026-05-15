"""
Object Detection Micro-Benchmarking Suite
==========================================

A production-ready, academic-grade benchmarking and profiling toolkit for
torchvision object detection models, targeting NVIDIA T4 GPUs on Google Colab.

Modules
-------
dataset : Single-image loading and preprocessing.
models_setup : Model construction, wrapper classes, and hook injection.
profiler_utils : torch.profiler configuration, CUDA Event timing, kernel analysis.
benchmark : Main CLI entry point orchestrating the full pipeline.
visualize : Publication-quality chart generation from profiling results.
"""

__version__ = "1.0.0"
__author__ = "Charles Kayssieh"
