# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
import numpy as np
import pytest

from recap_rfs.data.datasets import SEQUENCES, load_tensor
from recap_rfs.preprocessing.mri import MRIPreprocessConfig, crop_around_mask, preprocess_mri_case


def test_crop_and_mask():
    x = np.ones((7, 9, 5))
    mask = np.zeros_like(x)
    with pytest.raises(ValueError, match="Empty tumour"):
        crop_around_mask(x, mask, (3, 3, 3))
    mask[0, 0, 0] = 1
    crop = crop_around_mask(x, mask, (3, 3, 3))
    assert crop[1, 1, 1] == 1 and crop.sum() == 8


def test_nifti_registration_and_six_sequence_crops(tmp_path):
    nib = pytest.importorskip("nibabel")
    sitk = pytest.importorskip("SimpleITK")
    old = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        grid = np.indices((40, 44, 24))
        r = sum(((a - c) / d) ** 2 for a, c, d in zip(grid, [18, 24, 10], [9, 10, 6]))
        rng = np.random.default_rng(3)
        vol = np.exp(-r) + 0.025 * rng.standard_normal(r.shape)
        mask = r < 0.5
        image = tmp_path / "scan.nii.gz"
        roi = tmp_path / "lesion.nii.gz"
        affine = np.diag([1.5, 1.5, 3.0, 1.0])
        nib.save(nib.Nifti1Image(vol.astype("float32"), affine), image)
        nib.save(nib.Nifti1Image(mask.astype("uint8"), affine), roi)
        cfg = MRIPreprocessConfig(crop_size=(12, 24, 20))
        result = preprocess_mri_case("fake", {k: image for k in SEQUENCES}, roi, tmp_path, cfg)
        for s in SEQUENCES:
            x = load_tensor(result[s])
            assert x.shape == (12, 24, 20) and x.std().item() > 0
        assert len(list((tmp_path / "fake/registered").glob("*.tfm"))) == 5
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(old)


def test_nnunet_command_with_stub(tmp_path, monkeypatch):
    from pathlib import Path

    from recap_rfs.preprocessing import segmentation

    img = tmp_path / "fake.nii.gz"
    img.write_bytes(b"fixture")

    def predict(cmd, env, check):
        assert cmd[0] == "nnUNetv2_predict" and check
        assert cmd[cmd.index("-d") + 1] == "999"
        assert (Path(cmd[cmd.index("-i") + 1]) / "fake_0000.nii.gz").read_bytes() == b"fixture"
        assert Path(env["nnUNet_results"]) == tmp_path / "nnUNet_results"
        (Path(cmd[cmd.index("-o") + 1]) / "fake.nii.gz").write_bytes(b"mask")

    monkeypatch.setattr(segmentation.subprocess, "run", predict)
    result = segmentation.run_nnunet_segmentation(img, tmp_path / "out", tmp_path, "999")
    assert result.read_bytes() == b"mask"


def test_gigapath_with_stub(tmp_path, monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    from types import ModuleType

    import torch
    import yaml

    from recap_rfs.data.datasets import read_rows, slide_bags

    stub = ModuleType("gigapath.pipeline")

    def tile_one_slide(slide_file, save_dir, level, tile_size):
        assert Path(slide_file).exists()
        folder = Path(save_dir) / "output" / "tile"
        folder.mkdir(parents=True)
        (folder / "x.png").touch()
        (folder / "dataset.csv").write_text("image\nx.png\n")

    stub.tile_one_slide = tile_one_slide
    stub.load_tile_slide_encoder = lambda **kw: (None, None)
    stub.run_inference_with_tile_encoder = lambda files, model, batch_size: {
        "coords": torch.zeros(len(files), 2),
        "tile_embeds": torch.ones(len(files), 8),
    }
    stub.run_inference_with_slide_encoder = lambda x, coords, model: {
        "last_layer_embed": x.mean(0, keepdim=True)
    }
    monkeypatch.setitem(sys.modules, "gigapath", ModuleType("gigapath"))
    monkeypatch.setitem(sys.modules, "gigapath.pipeline", stub)
    monkeypatch.syspath_prepend(str(tmp_path))
    cfg = tmp_path / "test.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"gigapath_repo": str(tmp_path)}}))
    (tmp_path / "fake.svs").touch()
    slides = tmp_path / "slides.csv"
    slides.write_text("patient_id,slide_id,stain,slide_path\n001,HE1,he,fake.svs\n")
    script = Path(__file__).resolve().parents[1] / "scripts/extract_gigapath_slide_embeddings.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--config", str(cfg), "--output-dir", str(tmp_path), "--slides-csv", str(slides)],
    )
    runpy.run_path(str(script), run_name="__main__")
    rows = read_rows(tmp_path / "slide_embedding_manifest.csv")
    assert rows.patient_id.tolist() == ["001"]
    rows["he_slide_embeddings"] = rows.embedding_path
    assert slide_bags(rows, tmp_path, 8)[0].shape == (1, 1, 8)
