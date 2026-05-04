"""
mlsyskit — a local-first ML toolkit for production-ready ML workflows.

Modules:
    tracker  — experiment tracking and comparison (local SQLite, no servers)
    data     — training data validation, splitting, and leakage detection
    monitor  — data drift and distribution shift detection
    features — define-once feature pipelines for training and inference
    cards    — automatic model card generation
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
