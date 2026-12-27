# MCI-to-AD Conversion Prediction on ADNI

## 1. Project Overview

This project investigates the prediction of conversion from Mild Cognitive Impairment (MCI) to Alzheimer's Disease (AD) using longitudinal and multimodal data from the Alzheimer's Disease Neuroimaging Initiative (ADNI).

The primary task is binary classification of:
- Progressive MCI (pMCI)
- Stable MCI (sMCI)

The prediction horizon is 36 months from baseline.

## 2. Dataset

- Source: Alzheimer's Disease Neuroimaging Initiative (ADNI).
- Main dataset: ADNIMERGE2 (Version: 0.1.4).
- Data type: Longitudinal tabular data.
- Observation unit: Individual participant (RID).
- Tables used: `DXSUM`, `ADSL`, `UCSFFSX7`, `UPENNBIOMK_ROCHE_ELECSYS` (CSF).

| Input group | Variables | Use |
| --- | --- | --- |
| Demographic | AGE, SEX, EDUC | Main analysis |
| Genetic | APOE4 (number of ε4 alleles) | Main analysis |
| Cognitive / functional | MMSCORE, ADASTT13, CDRSB, FAQTOTAL, RAVLTIMM | Main analysis, with and without this group |
| MRI (FreeSurfer 7) | Hippocampus, entorhinal cortex, lateral ventricles (left and right), ICV (normalisation only) | Main analysis |
| CSF (Roche Elecsys) | ABETA42, TAU, PTAU, with censoring and missingness flags | Merged into the H = 36 feature table; no model trained yet |
| Amyloid PET status | AMYSTAT | Secondary analysis only (not available in ADNI-1) |

Raw ADNI data are stored locally and are not included in this repository.

## 3. Repository Structure
- `src/`:
  - `paths.py`
  - `modality_utils.py`
  - `cohort_MCI_bl.py`
  - `modality_availability.py`
  - `bl_diagnose.py`
  - `both_blank.py`
- `data/`: Local data directory (excluded from Git).

## 4. Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

Python 3.11 or newer is required.

## 5. Data Preparation

1. Obtain authorized access to ADNI.
2. Download ADNIMERGE2 (0.1.4) and its data dictionary.
3. Export the four tables above to CSV (`DXSUM.csv`, `ADSL.csv`, `UCSFFSX7.csv`, `UPENNBIOMK_ROCHE_ELECSYS.csv`) into one local folder.
4. Set the input and output folders.

   Windows (then open a new terminal):

   ```bat
   setx ADNI_DATA_DIR "C:\path\to\selected"
   setx ADNI_OUT_DIR "C:\path\to\selected\outputs"
   ```

   Linux / macOS:

   ```bash
   export ADNI_DATA_DIR="/path/to/selected"
   export ADNI_OUT_DIR="/path/to/selected/outputs"
   ```

   Defaults: `data/selected` and `<ADNI_DATA_DIR>/outputs`.
5. Record the dataset version and download date.
6. Run from the repository root:

   ```bash
   python src/cohort_MCI_bl.py
   python src/modality_availability.py
   ```

   `modality_availability.py` also writes `model_table_h36.csv` (participant-level
   features and labels) to `<ADNI_OUT_DIR>/modality_availability_output/`.
   Keep this file local; do not commit or share it.

## 6. Research Scope

The MVP focuses on:
- MCI cohort construction.
- Binary classification at a 36-month horizon.
- Initial dataset inspection and Data Card.
- Missing data and modality availability analysis.

Survival analysis is considered an extension and is not part of the initial MVP.

## 7. Data Protection

Raw ADNI data, CSV files, R data files and downloaded archives must not be committed to this repository.

## 8. Reproducibility

Record Python and library versions, dataset version, processing configuration and random seeds when applicable.