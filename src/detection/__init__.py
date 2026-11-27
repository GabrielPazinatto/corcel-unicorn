"""
UNICORN Stage 1: Supervised token-level orthographic error detection.
"""

from src.detection.loader import CorcelTokenLoader
from src.detection.metrics import (
    DetectionMetrics,
    compute_detection_metrics,
    find_optimal_threshold,
)
from src.detection.tabular import TabularErrorDetector, TabularFeatureExtractor

__all__ = [
    "CorcelTokenLoader",
    "DetectionMetrics",
    "TabularErrorDetector",
    "TabularFeatureExtractor",
    "compute_detection_metrics",
    "find_optimal_threshold",
]
