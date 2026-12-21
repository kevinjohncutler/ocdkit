"""Procedural noise on any torch device.

``simplex``: OpenSimplex noise in PyTorch (Triton kernel on CUDA), value for value the same as the ``opensimplex``
package for the same seed, in 2D, 3D, and 4D, for single fields and batches with per-field seeds and scales.
"""
from .simplex import simplex_noise, simplex_noise_batched, simplex_tables

__all__ = ["simplex_noise", "simplex_noise_batched", "simplex_tables"]
