"""Baseline masking, masked-region detection and field inference (Yarin, tasks #6, #20, #24). Never reads ground truth (rule 1)."""

from sharesafe.masking.field_inference import infer_field_type

__all__ = ["infer_field_type"]
