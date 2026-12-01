# Paderborn — Does a fault classifier transfer to another bearing?

[繁體中文](README.md)

Vibration and current features vary across physical bearings. Hundreds of windows from one familiar bearing do not establish that a model can diagnose a new bearing. This study splits by **physical bearing** and classifies healthy, inner-ring, and outer-ring conditions on held-out bearings at 900 rpm.

An MLP over 76 signal features with unlabeled ClusterAlign reaches 84.61% window-level accuracy and 82.73% balanced accuracy across five folds × three seeds. Three bearings are almost entirely misclassified, a material limitation behind the average.

## Method and split

```mermaid
flowchart LR
    A[Vibration and current MAT] --> B[76 signal features]
    B --> C[Source-bearing MLP]
    D[Target recordings 1–10<br/>unlabeled] --> E[ClusterAlign]
    C --> E
    E --> F[Target recordings 11–20<br/>evaluation only]
```

- **Unit:** 29 usable physical bearings, only six healthy. Each 64 kHz vibration recording yields three nonoverlapping 65,536-sample windows. Windows from one bearing are not independent bearings.
- **Source and target:** five bearing-disjoint folds. Source training uses other bearings at 1500 and 900 rpm; target adaptation and evaluation use 900 rpm. Target recordings 1–10 are unlabeled Adapt; 11–20 are Test.
- **ClusterAlign:** source class centers initialize target pseudo-labels, followed by center updates. Adaptation combines supervised source loss, target pseudo-labels, and same-class center alignment. Alignment is disabled when pseudo-label groups are too imbalanced or too small. Target Test labels do not enter training.
- **Evaluation:** the same five outer folds run with three seeds. Metrics are averaged over held-out runs, not represented as 15 independent bearing cohorts.

## Results

| Method | Accuracy | Balanced accuracy | Mean worst-bearing accuracy |
|---|---:|---:|---:|
| 76-feature MLP, no adaptation | 79.06% | 77.04% | 24.67% |
| **76-feature MLP + ClusterAlign** | **84.61%** | **82.73%** | 34.44% |
| 76-feature MLP + MMD | 80.24% | 78.53% | 26.89% |
| New physical features + ClusterAlign | 80.61% | 79.09% | 20.44% |

The first three rows come from the [five-fold summary](results/bearing_cv/summary.csv); the new-feature result is in the [outer audit](results/audit/physics_formal_summary.csv) under the same held-out bearings and seeds. The new features raised source-only inner balanced accuracy from 71.84% to 73.89% across 20 inner splits, qualifying for an outer test. Outer accuracy then fell by 4.00 percentage points versus the selected model, so the feature change was rejected.

![Balanced accuracy by fold](docs/img/paderborn_fold_balanced_accuracy.png)

### Difficult bearings

The selected model scores **0%, 1.11%, and 0%** on K002 (healthy), KA03 (outer), and KI05 (inner). An audit of 240 relevant MAT files found no duplicate SHA-256 files, nonfinite signal values, or obvious clipping plateaus. Official metadata supports the labels. In source-standardized feature space, the nearest source bearing for each is from another class; added periodicity, phase, and cross-sensor features did not resolve this. The evidence shows a representation failure, not proof that the labels are wrong or the classes are mathematically inseparable. See the [decision and hard-bearing audit](results/audit/final_decision.json).

## Reproduce

Obtain the MAT files from the [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) and place bearing directories under `data/raw/Paderborn/`. From this repository root:

```bash
python -m pip install -r requirements.txt
python scripts/step13b_prepare_paderborn_v2.py
python scripts/step27_paderborn_bearing_cv.py
```

Preparation writes `data/processed/paderborn_features_v2.csv`; the model reads it and defaults to `results/paderborn_step27_bearing_cv/`. The published [fold manifest](results/bearing_cv/manifest.json), [window predictions](results/bearing_cv/predictions.csv), and summaries support an audit. The `paderborn_final_physics_*.py` scripts require raw MAT and waveform caches; those outputs, early experiment batches, and model weights are excluded.

## Limits and source

Worst-bearing performance is far below the mean. There are only six healthy bearings, so grouped results are sensitive to individual devices. The new periodic features use downsampled 16 kHz signals and do not constitute a full 64 kHz high-frequency analysis. This is exploratory grouped cross-validation on public data inspected during development, not an external blind test or production deployment. The [data provider](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) requires attribution and licenses the data under CC BY-NC 4.0; raw signals are not redistributed here.
