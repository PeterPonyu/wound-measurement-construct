#!/bin/bash
# All analyses in order. Large intermediate files go to work/ (or WORK), tables to results/.
set -e
cd "$(dirname "$0")"
run() { echo "== $*"; python "$@"; }
run counts.py
run primary_contrasts.py
run ulcer_thresholds.py
run variance_shares.py
run topic_search.py
run healing_sensitivity.py
run planning.py
run acute_projection.py
run attribution_profiles.py
run published_markers.py
run published_markers_missing.py
run technical_controls.py cells
run technical_controls.py thinning
run acute_attribution.py
run reference_sensitivity.py
run matched_depth.py
run tissue_composition.py
run attribution_checks.py
run acute_time_course.py
run recluster.py prep
run recluster.py table
for seed in 0 1 2 3 4 5 6 7 8 9; do run recluster_repeats.py $seed; done
run recluster_repeats.py table
run refits.py 0 1
run refit_tables.py
run capacity_refits.py fit 0 1
run capacity_refits.py table
run continuous_scores.py
run skewed_scores.py
run specimen_summary.py
run simulated_people.py 0
run simulated_skew.py
run simulated_counts.py 0 1
run lupus_cells.py
run lupus_blood.py 0 1
run lupus_monocyte_cells.py
run lupus_monocytes.py 0 1
run simulation_lupus_tables.py
run lupus_monocyte_table.py
run lupus_patient_tests.py
run lupus_topics.py
run figure_values.py lupus
run figure_values.py continuous
run figure_values.py embed
run checks_together.py
run independent_arrays.py
for part in acute carryover lineages topics shared limits; do run tissue_links.py $part; done
for part in lineages shared; do run tissue_links_controls.py $part; done
run gene_detection.py
for part in cells tables checks source; do run other_ulcers.py $part; done
run perfect_separation.py
run fibroblast_states.py
run melanocytes.py
run published_scores.py
run other_models.py topic 0
for kind in lda nmf; do for seed in 0 1 2; do run other_models.py $kind $seed; done; done
run other_models.py table
