# RECAP

RECAP uses preoperative MRI to estimate the risk of recurrence or death after resection of hepatocellular carcinoma. **RECAP-MRI** combines six MRI sequences. **RECAP-Clinical** adds the MRI score to five preoperative clinical predictors. Histopathology provides supervision during training only.

[中文操作指南](docs/pipeline.md) · [Configuration](configs/recap.yaml) · [Input templates](data/) · [Tests](tests/)

## Research use

Version 0.1.0 includes training, inference and evaluation code. This research implementation has not been clinically validated. The repository contains no patient records, trained weights or clinical performance estimates.

## Model overview

The endpoint is recurrence-free survival (RFS), measured from resection to the first documented recurrence or death from any cause, whichever occurs first. Patients without either event are right-censored at their last confirmed event-free follow-up.

| Step | Inputs | Implementation | Output |
|---|---|---|---|
| Lesion preparation | Preoperative MRI and a reviewed lesion mask | Optional nnU-Net v2 segmentation, rigid registration to the portal venous phase and a common lesion-centred crop | Six aligned volumes |
| Pathology supervision | Training patients' H&E slides and RFS | External Prov-GigaPath tile and slide features, gated attention across slides and Cox supervision | Frozen patient-level reference |
| RECAP-MRI | T1WI, T2WI, DWI, AP, PVP and DP crops | Six independently trainable encoders initialised from MARS, feature concatenation and a shared patient embedding | MRI log relative hazard |
| Clinical-only (C1) | Sex, maximum tumour diameter, multiplicity, log AFP and continuous ALBI score | Multivariable Cox regression | Clinical reference score |
| RECAP-Clinical (C2) | The five C1 predictors and the MRI score | A separately fitted multivariable Cox regression | Combined log relative hazard |

The MRI survival head and the training-only alignment head share the same patient embedding. Training uses the Cox partial likelihood with Breslow ties and a weighted cosine penalty for matched MRI and H&E representations. The deployment checkpoint excludes the pathology model and alignment head.

## Installation

Use Python 3.10–3.12. In a fresh environment, install the package and run the CPU example.

~~~bash
git clone https://github.com/HepatoAI-Lab/RECAP.git
cd RECAP
python -m venv .venv
~~~

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS.

~~~bash
python -m pip install -r requirements.txt
python -m recap_rfs demo --out outputs/demo
~~~

The demo runs training, prediction and evaluation with 32 training and 32 held-out test records, random tensors and a small convolutional encoder. It checks software behaviour without external models. Use a fresh output directory for each run.

## Data contract

Use one unique pseudonym per patient. Assign patients to splits before preprocessing and keep all slides and scans from a patient in the same split. Specify times in months.

| File | Contents |
|---|---|
| [MRI cases](data/mri_cases.example.csv) | Six preoperative image paths and a binary index-lesion mask |
| [H&E slides](data/slides.example.csv) | Slide identifiers, paths and patient identifiers for training patients only |
| [Cohort](data/cohort.example.csv) | Centre, split, RFS fields and clinical variables |
| [Joined manifest](data/recap_manifest.example.csv) | One row per patient with MRI tensor paths and training slide embeddings |
| [Preoperative inputs](data/preoperative.example.csv) | MRI crops and clinical predictors, with no outcomes or pathology |
| [Follow-up](data/followup.example.csv) | Held-out patient identifiers, centres, RFS times and event indicators |
| [Follow-up windows](data/windows.example.csv) | Optional upper limits for AUC horizons and curve follow-up by centre |

- Set `RFS_time` to the first event or censoring time. Set `RFS_event=1` for recurrence or death and `0` for censoring. Count a recurrence followed by death once, at recurrence.
- When available, specify `first_event_type` as `recurrence`, `death` (before recurrence) or `censored`. Omit this column if only the composite endpoint is known. The code checks consistency and never infers recurrence from a death flag.
- Code `female` as 1 for female and 0 for male. Supply `diameter_cm`, integer `tumour_count`, raw positive `afp_ng_ml` and the continuous `albi_score`. The code derives multiplicity (at least two tumours) and takes the natural log of AFP.

## Main workflow

Copy the [configuration](configs/recap.yaml) to `local/recap.yaml`. The [pipeline guide](docs/pipeline.md) covers segmentation, registration and H&E feature extraction. Configure your licensed MARS implementation, compatible weights and feature dimensions before training. The external adapters require local verification.

~~~bash
recap-rfs manifest --mri local/images.csv --cohort local/cohort.csv --slides outputs/he/slide_embedding_manifest.csv --out local/patients.csv
recap-rfs train --manifest local/patients.csv --config local/recap.yaml --alignment paired --device cuda --out outputs/paired
recap-rfs predict --manifest local/preoperative.csv --checkpoint outputs/paired/recap.pt --device cuda --out outputs/predictions.csv
recap-rfs evaluate --predictions outputs/predictions.csv --followup local/followup.csv --months 12 24 36 48 60 --out outputs/evaluation
~~~

Use `--alignment none` to omit pathology guidance or `--alignment shuffled` to deliberately mismatch training pairs. Hold the split and MRI initialisation fixed across comparisons. Use `--mri-only` during training and prediction to skip clinical models. Keep `training.local.json` alongside `recap.pt` locally so prediction can check for training identifiers.

## Risk groups and evaluation

Higher scores indicate greater relative hazard of the composite event. The reference implementation freezes a separate training median for each model. Scores strictly above the cutoff enter the high-risk group. These scores have no absolute probability scale. The combined model uses in-sample training scores, which may introduce optimism. Freeze the evaluation plan and verify cutoffs before independent validation.

| Output | Interpretation |
|---|---|
| `predictions.csv` | Per-patient scores and risk groups |
| `performance.csv` | Harrell's C, event counts and cumulative/dynamic IPCW AUC by model and centre |
| `stratified_c_index.csv` | Concordance across all comparable pairs formed within centres |
| `km.csv` | Kaplan–Meier RFS estimates, patients at risk, events and censoring by group |
| `cumulative_incidence.csv` | Aalen–Johansen estimates for recurrence and death before recurrence when first-event types are supplied |

Death before recurrence counts as an event in RFS and as a competing event for recurrence incidence. The estimates are descriptive. AUC is reported as `NA` if follow-up support is inadequate. Use `--windows local/windows.csv` to restrict reporting for centres with shorter follow-up. Curve truncation leaves full-follow-up concordance unchanged.

## Tests

~~~bash
python -m pytest -q
python -m ruff check recap_rfs scripts tests
~~~

Tests cover the composite endpoint, competing events, risk sets, alignment controls, leakage checks, clinical predictors and prediction without postoperative inputs. External model interfaces are tested with local fixtures.

## Attribution and license

Adapted from [HepatoAI-Lab/SCOPE](https://github.com/HepatoAI-Lab/SCOPE/tree/7e6ea4af8e3a06a91515c87d481ee8176dabe399), building on [PAIR-TLS](https://github.com/HepatoAI-Lab/PAIR-TLS) and PIVOT. RECAP introduces the recurrence-free survival endpoint, clinical comparators and competing-event evaluation. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the Apache 2.0 terms and attribution. External models and datasets retain their own access requirements.
