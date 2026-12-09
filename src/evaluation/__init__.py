"""Evaluation module."""

from src.evaluation.metrics import (
    compute_colorfulness_hs,
    evaluate_model_comprehensive,
)
from src.evaluation.clean_fid_wrapper import (
    compute_verified_clean_fid,
    CLEANFID_AVAILABLE,
)
from src.evaluation.discriminator_diagnostics import (
    run_discriminator_diagnostics,
    compute_distribution_overlap,
)
from src.evaluation.visualizer import (
    plot_image_colorization_comparison,
    plot_training_curves,
)

__all__ = [
    "compute_colorfulness_hs",
    "evaluate_model_comprehensive",
    "compute_verified_clean_fid",
    "CLEANFID_AVAILABLE",
    "run_discriminator_diagnostics",
    "compute_distribution_overlap",
    "plot_image_colorization_comparison",
    "plot_training_curves",
]
