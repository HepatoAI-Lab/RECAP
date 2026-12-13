# Adapted from SCOPE and PAIR-TLS for RECAP (2026). See NOTICE.
from __future__ import annotations

import sys
from pathlib import Path


def _add_repo_to_path(repo: str | Path) -> Path:
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def tile_slide_with_gigapath(
    slide_path: str | Path,
    output_dir: str | Path,
    gigapath_repo: str | Path = "../prov-gigapath",
    level: int = 0,
    tile_size: int = 256,
) -> Path:
    """Tile one WSI using the Prov-GigaPath preprocessing implementation."""

    _add_repo_to_path(gigapath_repo)
    try:
        from gigapath.pipeline import tile_one_slide
    except Exception as exc:  # pragma: no cover - depends on local GigaPath deps
        raise ImportError("Could not import Prov-GigaPath tiling utilities.") from exc
    output_dir = Path(output_dir)
    tile_one_slide(
        slide_file=str(slide_path), save_dir=str(output_dir), level=level, tile_size=tile_size
    )
    candidates = list(output_dir.rglob("dataset.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one tile dataset.csv under {output_dir}.")
    return candidates[0]
