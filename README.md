# Four checks for learned single-cell programme scores

Programme scores learned from single-cell data are often named after their top genes and compared between patients. This repository holds four checks for such scores, and the analysis of a fibroblast topic score in diabetic foot ulcers that uses them.

| Check | Question | Function |
|:--|:--|:--|
| 1 Decompose | Do people differ in how many cells score high, or in how high they score? | `checks.decompose` |
| 2 Attribute | Which genes does the encoder use? | `checks.attribute` |
| 3 Aggregate | Does the difference hold with people as units? | `checks.aggregate` |
| 4 Calibrate | How often would the search over programmes find this much by chance? | `checks.calibrate` |

## Use the checks

`checks.py` is a single file that needs numpy and pandas; `attribute` also needs PyTorch.

```python
import checks

checks.decompose(score, person, cut=0.2)
checks.aggregate(score, person, group, positive="healed")
checks.calibrate(programme_weights, person, group, positive="healed")
```

`python example.py` applies them to a small simulated cohort without a true effect. The best of 15 programmes reaches p = 0.04 between 7 and 4 patients; calibration gives p = 0.48.

## Contents

| Folder | Content |
|:--|:--|
| `analysis/` | analysis scripts; `common.py` holds the shared functions |
| `figures/` | figure scripts |
| `tests/` | tests of `checks.py` |

The trained topic model, the topic weights of each cell and the tables read by the scripts are deposited at https://doi.org/10.6084/m9.figshare.35497099. Unpack `source_data.zip` in this folder; it adds `model/`, `data/` and `results/`.

## Repeat the analysis

Python 3.13: `pip install -r requirements.txt`. Place these files in `raw/`, or set `RAW_DATA`:

| Source | File |
|:--|:--|
| GEO GSE165816 | `GSE165816_RAW.tar` |
| GEO GSE241132 | `GSE241132/GSE241132_cell_metadata.txt.gz` and the 12 sample archives in `GSE241132/per_gsm/` |
| GEO GSE223964, GSE245703 | the `GSM*.h5` files and the series matrix, in one folder per series |
| GEO GSE268834 | the series matrix in `GSE268834/`, and the 8 sample matrices with their feature and barcode files in `GSE268834/per_gsm/` |
| GEO GSE80178 | `GSE80178_series_matrix.txt.gz` |
| CZ CELLxGENE Discover, lupus blood (Perez et al., 2022) | `lupus_blood.h5ad` |
| MSigDB 2024.1.Hs | `h.all.v2024.1.Hs.symbols.gmt` |

`bash analysis/run_all.sh` runs the scripts in order. `python analysis/replay.py` recomputes the topic weights from the GSE165816 counts with the trained model, and `python analysis/train.py` repeats its fit after `counts.py`. On the type of GPU used first (RTX 5090 Laptop), the refit is identical. Model fits need CUDA.

| Topic | Scripts in `analysis/` |
|:--|:--|
| Simulated cohorts and counts | `simulated_people`, `simulated_skew`, `simulated_counts`, `checks_together` |
| Lupus blood | `lupus_cells`, `lupus_monocyte_cells`, `lupus_blood`, `lupus_monocytes`, `lupus_patient_tests`, `lupus_topics` |
| Prevalence and intensity | `primary_contrasts`, `variance_shares`, `continuous_scores`, `skewed_scores` |
| Attribution | `attribution_profiles`, `attribution_checks`, `reference_sensitivity`, `independent_arrays`, `fibroblast_states`, `melanocytes` |
| Other models and published scores | `other_models`, `published_scores` |
| Healing | `topic_search`, `healing_sensitivity`, `perfect_separation`, `published_markers`, `published_markers_missing`, `recluster`, `recluster_repeats`, `planning` |
| Ulcers and intact skin | `ulcer_thresholds`, `matched_depth`, `technical_controls`, `tissue_composition`, `tissue_links`, `tissue_links_controls` |
| Refits | `refits`, `refit_tables`, `capacity_refits` |
| Other ulcer cohorts | `other_ulcers` |
| Acute wounds | `acute_projection`, `acute_time_course`, `acute_attribution`, `gene_detection` |

People are labelled `NCOMMS2022_S01` to `S27`, after their number in the source study.

## Citation and licence

See `CITATION.cff`. MIT licence. Public source data keep the terms of their archives.
