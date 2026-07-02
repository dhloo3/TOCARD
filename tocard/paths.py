"""Project paths shared by scripts and package modules."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(*parts: str) -> Path:
    """Return a path relative to the repository root."""
    return PROJECT_ROOT.joinpath(*parts)

