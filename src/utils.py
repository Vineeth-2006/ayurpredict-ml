"""
Shared utility functions for the Ayurvedic Herb Recommender pipeline.
"""
import json
import logging
from pathlib import Path


def setup_logging(level=logging.INFO):
    """Configure consistent logging across all modules."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("ayurvedic_pipeline")


def save_json(data: dict, filepath: Path):
    """Save a dictionary to a JSON file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: Path) -> dict:
    """Load a JSON file into a dictionary."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path):
    """Create directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)
