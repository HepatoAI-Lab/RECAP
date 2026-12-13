#!/usr/bin/env python
# Adapted from SCOPE and PAIR-TLS for RECAP (2026). See NOTICE.
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--slides-csv", required=True, help="CSV with slide_id, patient_id, stain, slide_path"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--level", type=int, default=0)
    args = parser.parse_args()

    import pandas as pd
    import torch

    from recap_rfs.utils.config import load_config, resolve_config_path

    cfg = load_config(args.config)
    gigapath_repo = Path(resolve_config_path(cfg, cfg["paths"]["gigapath_repo"]))
    if str(gigapath_repo) not in sys.path:
        sys.path.insert(0, str(gigapath_repo))

    from gigapath.pipeline import (
        load_tile_slide_encoder,
        run_inference_with_slide_encoder,
        run_inference_with_tile_encoder,
    )

    output_dir = Path(args.output_dir)
    tile_root = output_dir / "tiles"
    embed_root = output_dir / "slide_embeddings"
    tile_root.mkdir(parents=True, exist_ok=True)
    embed_root.mkdir(parents=True, exist_ok=True)

    tile_encoder, slide_encoder = load_tile_slide_encoder(
        local_tile_encoder_path=resolve_config_path(
            cfg, cfg["paths"].get("gigapath_tile_checkpoint", "")
        )
        or "",
        local_slide_encoder_path=resolve_config_path(
            cfg, cfg["paths"].get("gigapath_slide_checkpoint", "")
        )
        or "",
        global_pool=False,
    )
    from recap_rfs.data.datasets import read_rows, require, validate_ids
    from recap_rfs.preprocessing import tile_slide_with_gigapath

    slides = read_rows(args.slides_csv, repeated=True)
    require(slides, ["slide_id", "stain", "slide_path"])
    validate_ids(slides["slide_id"])
    if not slides.stain.str.lower().isin(["he", "h&e"]).all():
        raise ValueError("Only H&E sections can guide RECAP training")
    records = []
    for row in slides.itertuples(index=False):
        slide_id = str(row.slide_id)
        patient_id = str(row.patient_id)
        stain = str(row.stain).lower()
        slide_path = str((Path(args.slides_csv).resolve().parent / row.slide_path).resolve(strict=True))
        slide_tile_dir = tile_root / slide_id
        dataset_csv = tile_slide_with_gigapath(
            slide_path, slide_tile_dir, gigapath_repo, args.level, args.tile_size
        )
        tile_df = pd.read_csv(dataset_csv)
        tile_paths = []
        for path in tile_df["image"]:
            file = Path(path)
            if not file.is_absolute():
                choices = [
                    p / file for p in (dataset_csv.parent, dataset_csv.parent.parent, slide_tile_dir)
                ]
                file = next((p for p in choices if p.is_file()), choices[0])
            tile_paths.append(str(file.resolve(strict=True)))
        tile_outputs = run_inference_with_tile_encoder(
            tile_paths, tile_encoder, batch_size=args.batch_size
        )
        slide_outputs = run_inference_with_slide_encoder(
            tile_outputs["tile_embeds"],
            tile_outputs["coords"],
            slide_encoder,
        )
        slide_embedding = slide_outputs["last_layer_embed"].squeeze(0).float().cpu()
        save_path = embed_root / f"{patient_id}_{stain}_{slide_id}.pt"
        torch.save(
            {
                "patient_id": patient_id,
                "stain": stain,
                "slide_id": slide_id,
                "embedding": slide_embedding,
            },
            save_path,
        )
        records.append(
            {
                "patient_id": patient_id,
                "stain": stain,
                "slide_id": slide_id,
                "embedding_path": str(save_path.resolve()),
            }
        )
    pd.DataFrame(records).to_csv(output_dir / "slide_embedding_manifest.csv", index=False)


if __name__ == "__main__":
    main()
