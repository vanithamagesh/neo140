# NEO-140

Code, trained models and predictions for the paper *Physics-Constrained Probabilistic Evidence Fusion Of Orbits And Multi-Survey Photometry For Sizing Near-Earth Asteroids* by V. Vanitha and M. Aditya.

NEO-140 estimates the diameter of a near-Earth asteroid from its orbit, its absolute magnitude H and whatever optical colours exist for it. The output is a full probability distribution, from which the code also gives the probability that the asteroid is larger than 140 m.

## Quick check

These commands recompute the main test-set results from the saved predictions. They need no download and no training.

```bash
pip install numpy pandas scipy
python check_results.py
```

Expected output for the 882 test asteroids (175 of them in the window 20.5 ≤ H ≤ 23.5):

| Model | NLL | RMSE (dex) | AUC, H window |
|---|---|---|---|
| Orbit prior only | −0.154 | 0.217 | 0.843 |
| Catalogue colours | −0.185 | 0.213 | 0.852 |
| + ZTF pair colours | −0.193 | 0.212 | 0.846 |
| + ZTF phase curve (reference model) | −0.218 | 0.209 | 0.852 |
| Cross-fitted + flag | −0.252 | 0.206 | 0.853 |

A fixed albedo of 0.14 gives an NLL of −0.022, an RMSE of 0.237 dex and a window AUC of 0.816. NLL is the mean negative log-likelihood of the infrared log diameter, so lower is better.

## Contents

| Path | What it holds |
|---|---|
| `model.py`, `train.py` | The network and its two-stage training |
| `build_dataset.py`, `augment_physics.py`, `ztf_pairs.py`, `fink_fetch.py`, `parse_labels.py`, `make_flags.py` | Data building |
| `evaluate.py`, `scoring_rules.py`, `export_predictions.py`, `check_results.py` | Evaluation and export |
| `ablation_summary.py` | Set-transformer ablation (Section 6.3) |
| `technical_analyses.py` | Sensitivity to H, uncertainty budget and residuals (Sections 6.1, 6.5 and 6.6, Table 6) |
| `selection_check.py` | Albedo shift between NEOWISE and test asteroids, metrics of Tables 5 and 8 (Table 7) |
| `crossfit_finetune.py`, `eval_crossfit.py` | Cross-fitted fine-tuning (Table 8) |
| `mb_compare.py` | Main-belt comparison with the method of Murray (2023) (Table 9) |
| `tabpfn_baseline.py` | TabPFN v2 baseline (Table 4) |
| `figures.py`, `phase_figure.py` | Result plots and tables |
| `fink_cutouts.py`, `fink_gallery.py`, `neowise_images.py`, `spitzer_images.py`, `ztf_fullframe.py`, `make_animation.py` | Survey images and animations, downloaded when run |
| `data/` | ZTF detections from Fink, catalogue extracts, infrared labels, pair colours and phase-curve fits |
| `models/` | Checkpoints, logs and saved test predictions, three seeds per configuration |
| `predictions/test_predictions.csv` | Median diameter, 68% interval and P(D > 140 m) for each of the 885 test asteroids and each model |
| `results/` | Saved evaluation outputs |

The plots in the paper were restyled for publication, so `figures.py` draws the same quantities in a plainer layout. The test set has 885 asteroids. Three also have a NEOWISE diameter and are marked `exclude`, which leaves the 882 used in the paper.

### Model folders

| Folder | Configuration |
|---|---|
| `runs1_catalogue_ablations` | Catalogue-colour ablations |
| `runs2_catalogue_only` | Catalogue colours |
| `runs3_ztf` | Averaged ZTF photometry |
| `runs4_pair` | Same-night ZTF pair colours |
| `runs5_phys` | Phase-curve inputs; `phys_full` is the reference model |
| `runs7_summary` | Set transformer replaced by per-colour summaries |
| `runs8_crossfit` | Cross-fitted fine-tuning (predictions only) |
| `runs_orbit` | Orbit prior only |

The colour models in `runs1_catalogue_ablations` were saved with an earlier encoder that read two values per measurement (no phase angle), so the current `model.py` does not load their `.pt` files. Their saved test predictions (`.npy`) work with the evaluation scripts.

## Installation

Python 3.13 was used.

```bash
pip install -r requirements.txt
```

The TabPFN baseline needs its own environment, because it requires an older scikit-learn: `pip install -r requirements-tabpfn.txt`.

## Rebuilding the results

```bash
./setup_workdir.sh work
```

This links the shipped files into the layout that the scripts expect. Next, download `ssoBFT-latest_Asteroid.parquet` as `work/dl/ssoBFT.parquet` and build the datasets with the commands under "Full pipeline". Evaluation then runs on the shipped predictions and checkpoints without retraining. Scripts that include TabPFN also need `runs6/`, which `tabpfn_baseline.py` creates.

### Data not included (download from the source)

| File | Size | Source |
|---|---|---|
| `ssoBFT-latest_Asteroid.parquet` | 574 MB | SsODNet, https://ssp.imcce.fr/data/ssoBFT-latest_Asteroid.parquet |
| `ssoft_shg1g2.parquet` | 82 MB | Fink, `POST https://api.ztf.fink-portal.org/api/v1/ssoft` with `{"flavor":"SHG1G2","output-format":"parquet"}` |
| NEOWISE diameters and albedos V2.0 | 27 MB | PDS Small Bodies Node, https://sbn.psi.edu/pds/resource/neowisediam.html (bundle `neowise_diameters_albedos_V2_0`) |
| Trilling et al. 2016 table source | n/a | arXiv:1608.03673 source (`neosurvey1.v5.tex`) |
| Trilling et al. 2010 table | n/a | AJ 140, 770 (journal; not redistributed) |
| `dataset_*.pt` | 350 MB each | Regenerated by `build_dataset.py` / `augment_physics.py` |
| NEOWISE, Spitzer and ZTF frames | 430 MB | Downloaded by `neowise_images.py`, `spitzer_images.py` and `ztf_fullframe.py` from IRSA (about 10 min) |
| TabPFN predictions (`runs6/`) | 388 MB | Regenerated by `tabpfn_baseline.py` (about 3 min per run on CPU) |

The label inputs are only needed to rebuild `data/labels/ir_labels.csv`, which is shipped.

### Full pipeline

Run every command from inside the `work` folder. The `out/`, `mb/` and `runs*/` folders there link to the shipped files, so a rerun overwrites them. Keep a copy if you want to compare. A full rerun of the training takes many hours on a CPU.

1. Fetch the ZTF detections (optional, since they are shipped in `data/fink`).

```bash
python ../fink_fetch.py out/neo_names.txt dl/fink/neo --batch 20 --workers 2
python ../fink_fetch.py out/mba_names.txt dl/fink/mba --batch 10 --workers 2
```

2. Build the datasets: catalogue colours, then pair colours, then phase-curve inputs.

```bash
python ../ztf_pairs.py --fink dl/fink/neo dl/fink/mba --bft dl/ssoBFT.parquet --out out/ztf_pairs.csv
python ../build_dataset.py --bft dl/ssoBFT.parquet --jpl out/sbdb_neo_diam.json --out out/dataset_cat.pt
python ../build_dataset.py --bft dl/ssoBFT.parquet --jpl out/sbdb_neo_diam.json --pairs out/ztf_pairs.csv --out out/dataset_pair.pt
python ../augment_physics.py --data out/dataset_pair.pt --bft dl/ssoBFT.parquet --fink dl/fink/neo dl/fink/mba --pairs out/ztf_pairs.csv --out out/dataset
```

3. Rebuild the label table and the test flags (optional, both are shipped).

```bash
python ../parse_labels.py --neowise dl/neowise_pds/neowise_diameters_albedos_V2_0/data/neowise_neos.csv --t10 TRILLING2010.txt --t16 neosurvey1.v5.tex --out out/ir_labels.csv
python ../make_flags.py --labels out/ir_labels.csv --names out/neo_query_names.csv --phys out/dataset_phys.pt --out out
```

4. Train (optional, the checkpoints are shipped). `phys_full` is the reference model.

```bash
for s in 0 1 2; do
  python ../train.py --data out/dataset_cat.pt  --config full            --seed $s --out runs2/catonly_full_s$s
  python ../train.py --data out/dataset_pair.pt --config full            --seed $s --out runs4/pair_full_s$s
  python ../train.py --data out/dataset_phys.pt --config full            --seed $s --out runs5/phys_beta_s$s
  python ../train.py --data out/dataset_hz.pt   --config fuse_hz         --seed $s --out runs5/phys_hz_s$s
  python ../train.py --data out/dataset_phys.pt --config fuse_hz         --seed $s --out runs5/phys_full_s$s
  python ../train.py --data out/dataset_phys.pt --config fuse_hz_summary --seed $s --out runs7/phys_summary_s$s
done
for c in control mix mix_flag; do for s in 0 1 2; do
  python ../crossfit_finetune.py --scratch . --config $c --seed $s --out runs8/cf_${c}_s$s
done; done
```

5. Run the TabPFN baseline in its own environment.

```bash
for f in avg avg_phys; do for s in 0 1 2; do
  python ../tabpfn_baseline.py --data out/dataset_phys.pt --features $f --context neo --seed $s --out runs6
done; done
```

6. Evaluate.

```bash
python ../evaluate.py --data out/dataset_phys.pt --runs runs2 runs4 runs5 runs_orbit --ref phys_full --flags out/test_flags_phys.csv --boot 500 --out out/results_phys.json
python ../ablation_summary.py . out/summary_ablation.json
python ../eval_crossfit.py . out/crossfit_eval.json
python ../selection_check.py . out/selection_check.json
python ../technical_analyses.py . out/technical.json
python ../scoring_rules.py .
python ../export_predictions.py . test_predictions.csv
python ../figures.py --scratch . --bft dl/ssoBFT.parquet --out ../output
```

7. Run the main-belt comparison. Repeat the second command for the configurations `orbit_osc`, `orbit_prop` and `full_prop` and for seeds 0 to 2.

```bash
python ../mb_compare.py --part murray --data out/dataset_cat.pt --bft dl/ssoBFT.parquet --out mb --n-nets 10 --max-epochs 300 --patience 20
python ../mb_compare.py --part neo140 --config orbit_prop --seed 0 --pre-epochs 100 --data out/dataset_cat.pt --bft dl/ssoBFT.parquet --out mb
python ../mb_compare.py --part eval --data out/dataset_cat.pt --bft dl/ssoBFT.parquet --out mb
```

## Data sources and licence

The code is under the MIT licence (see `LICENSE`). The files in `data/` are extracts of public catalogues: SsODNet (IMCCE), the JPL Small-Body Database, the NEOWISE archive of the NASA Planetary Data System, the published Spitzer tables, and ZTF detections served by the Fink broker. Those extracts stay under the terms of their sources. Please cite the sources when you use them.

## Contact

V. Vanitha, vanikkdi@gmail.com
