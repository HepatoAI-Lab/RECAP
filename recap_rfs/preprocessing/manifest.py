# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Join preoperative MRI and follow-up with training-only slides, adapted from PAIR-TLS."""

from pathlib import Path

from ..data.datasets import SEQUENCES, outcomes, read_rows, require


def build_patient_manifest(mri_csv, outcomes_csv, slide_csv, output):
    images, cohort = read_rows(mri_csv), read_rows(outcomes_csv)
    require(images, SEQUENCES)
    require(cohort, ["center", "split"])
    if not set(cohort.split) <= {"train", "val", "test", "external"}:
        raise ValueError("Unknown split")
    if set(images.patient_id) != set(cohort.patient_id):
        raise ValueError("MRI and cohort ID sets differ")
    if set(cohort.columns).intersection([*SEQUENCES, "he_slide_embeddings"]):
        raise ValueError("Image columns must come from MRI / H&E source CSVs")
    outcomes(cohort)
    for seq in SEQUENCES:
        images[seq] = images[seq].map(lambda x: str((Path(mri_csv).resolve().parent / x).resolve()))
    paths = [Path(x) for x in images[list(SEQUENCES)].to_numpy().ravel()]
    if len(set(paths)) != len(paths):
        raise ValueError("Repeated MRI tensor path across patients or sequences")
    joined = cohort.merge(images[["patient_id", *SEQUENCES]], on="patient_id", validate="1:1")
    if slide_csv:
        slides = read_rows(slide_csv, repeated=True)
        require(slides, ["stain", "embedding_path"])
        slides = slides.loc[slides.stain.str.lower().isin(["he", "h&e"])].copy()
        train_ids = set(cohort.loc[cohort.split == "train", "patient_id"])
        if set(slides.patient_id) != train_ids:
            raise ValueError("H&E manifest must contain exactly the training patients")
        slides["path"] = slides.embedding_path.map(
            lambda x: str((Path(slide_csv).resolve().parent / x).resolve())
        )
        if slides.path.map(Path).duplicated().any():
            raise ValueError("Repeated slide path")
        joined["he_slide_embeddings"] = joined.patient_id.map(
            slides.groupby("patient_id").path.agg(";".join)
        ).fillna("")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(output, index=False)
