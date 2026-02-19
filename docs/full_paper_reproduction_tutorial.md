# Full Paper Reproduction Tutorial (Beginner-Friendly)

This guide extends the Day 1-10 tutorial and aims to reproduce the **full paper claims** in tutorial form:

1. Sample stratification at single-cell resolution.
2. Clinically relevant stratification in COVID and IBD cohorts.
3. Small-molecule grouping in perturbation data (SCIPLEX).
4. Mapping each abstract claim to concrete output files.

---

## A. Setup once

```bash
./scripts/install_dependencies.sh
source .venv/bin/activate
python scripts/day01_environment_check.py
```

---

## B. Download Phase 2 datasets

```bash
python scripts/full_paper/01_download_phase2_data.py --download-covid-full --download-sciplex
```

For IBD, see:
- `data/raw/IBD_manual_download_instructions.md`

Place IBD file here:
- `data/raw/ibd_scp1884.h5ad`

---

## C. Full COVID workflow (Haniffa cohort)

Run:

```bash
python scripts/full_paper/02_run_covid_full_workflow.py --max-epochs 400 --batch-size 1024
```

Main outputs:
- `results/full_paper/covid/distances/local_sample_distances.nc`
- `results/full_paper/covid/figures/cd16_sample_distance_heatmap.png`
- `results/full_paper/covid/de/de_results.nc`
- `results/full_paper/covid/da/da_results.nc`
- `results/full_paper/covid/figures/de_effect_embedding.png`
- `results/full_paper/covid/figures/da_effect_embedding.png`

What this demonstrates:
- sample stratification
- guided clinical signal (Covid vs Healthy)

---

## D. Full IBD workflow

Run core stratification:

```bash
python scripts/full_paper/03_run_ibd_workflow.py
```

Optional guided analysis (if your covariate/target levels match your file):

```bash
python scripts/full_paper/03_run_ibd_workflow.py --run-guided --covariate-key Type --target-level CD
```

Main outputs:
- `results/full_paper/ibd/distances/local_sample_distances.nc`
- `results/full_paper/ibd/figures/sample_distance_heatmap.png`
- (optional) `results/full_paper/ibd/de/de_results.nc`
- (optional) `results/full_paper/ibd/da/da_results.nc`

What this demonstrates:
- cohort stratification in IBD data
- optional guided analysis if metadata levels are configured correctly

---

## E. SCIPLEX workflow (small-molecule grouping)

Run:

```bash
python scripts/full_paper/04_run_sciplex_workflow.py --n-groups 8
```

Main outputs:
- `results/full_paper/sciplex/distances/local_sample_distances.nc`
- `results/full_paper/sciplex/molecule_groups/sample_group_assignments.csv`
- `results/full_paper/sciplex/molecule_groups/molecule_group_heatmap.png`
- `results/full_paper/sciplex/molecule_groups/molecule_dominant_group.csv`

What this demonstrates:
- de novo grouping of perturbation samples / molecules using MrVI distance structure

---

## F. Abstract claim checklist report

Generate:

```bash
python scripts/full_paper/06_generate_abstract_claim_checklist.py
```

Output:
- `results/full_paper/abstract_claim_checklist.md`

This file maps claims to evidence files and marks each claim as DONE/MISSING.

---

## G. Jupyter / VS Code notebook runners (Phase 2)

Use the notebooks in `notebooks/full_paper/` to run the same workflows cell-by-cell.

---

## H. Practical note about figure differences

Your figures can differ from publication figures due to:
- data subset/full-data differences
- random seed and stochastic optimization
- package version differences
- hardware differences

Reproduction target is **qualitative scientific agreement**, not exact pixel match.

