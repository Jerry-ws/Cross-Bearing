# Paderborn — Cross-bearing fault diagnosis

[繁體中文](README.md)

Vibration features vary across physical bearings. Hundreds of windows from one familiar bearing do not establish that a model can diagnose a new bearing. This study splits by **physical bearing** and classifies healthy, inner-ring, and outer-ring conditions on held-out bearings at 900 rpm.

An MLP over 76 signal features with unlabeled ClusterAlign reaches 84.61% window-level accuracy and 82.73% balanced accuracy across five folds × three seeds. Three bearings are almost entirely misclassified, a material limitation behind the average.

## Method and split

```mermaid
flowchart LR
    A[64 kHz vibration MAT] --> B[76 vibration features]
    B --> C[Source-bearing MLP]
    D[Target recordings 1–10<br/>unlabeled] --> E[ClusterAlign]
    C --> E
    E --> F[Target recordings 11–20<br/>evaluation only]
```

- **Unit:** 29 usable physical bearings, only six healthy. Each 64 kHz vibration recording yields three nonoverlapping 65,536-sample windows. Windows from one bearing are not independent bearings.
- **Source and target:** five bearing-disjoint folds. Source training uses other bearings at 1500 and 900 rpm; target adaptation and evaluation use 900 rpm. Target recordings 1–10 are unlabeled Adapt; 11–20 are Test.
- **ClusterAlign:** source class centers initialize target pseudo-labels, followed by center updates. Adaptation combines supervised source loss, target pseudo-labels, and same-class center alignment. Alignment is disabled when pseudo-label groups are too imbalanced or too small. Target Test labels do not enter training.
- **Evaluation:** the same five outer folds run with three seeds. Metrics are averaged over held-out runs, not represented as 15 independent bearing cohorts.

The selected model's 76 features use the vibration channel only. They include time-domain RMS, peak, kurtosis and crest factor, envelope-spectrum BPFO/BPFI order energy, and peak prominence near characteristic frequencies. For example, $\mathrm{RMS}(x)=\sqrt{N^{-1}\sum_i x_i^2}$ and $\mathrm{crest}(x)=\max_i|x_i|/\mathrm{RMS}(x)$. Order energy sums spectral energy around a characteristic-frequency harmonic and divides it by total analyzed-band energy; orders are measured relative to shaft speed. `prepare_paderborn_features.py` defines the full feature set. Later experiments tested cross-sensor vibration/current features, but they did not pass the source-bearing inner-validation gate and were not evaluated in the formal outer folds.

ClusterAlign assigns target pseudo-labels from cosine similarity between target embeddings and source class centers, then updates centers for at most 10 iterations. Adaptation minimizes $L=L_{\mathrm{source\ CE}}+r(0.3L_{\mathrm{pseudo\ CE}}+0.1L_{\mathrm{center}})$, with $r$ ramped over the first 40% of adaptation epochs. Center loss averages same-class source–target squared distances. If a pseudo-label class has fewer than six samples or one class exceeds 75%, alignment is disabled and only source supervision remains. The teacher uses a 0.99/0.01 EMA update.

## Results

| Method | Accuracy | Balanced accuracy | Mean worst-bearing accuracy |
|---|---:|---:|---:|
| 76-feature MLP, no adaptation | 79.06% | 77.04% | 24.67% |
| **76-feature MLP + ClusterAlign** | **84.61%** | **82.73%** | 34.44% |
| 76-feature MLP + MMD | 80.24% | 78.53% | 26.89% |
| New physical features + ClusterAlign | 80.61% | 79.09% | 20.44% |

The first three rows come from the [five-fold summary](results/bearing_cv/summary.csv); the new-feature result is in the [outer audit](results/audit/physics_formal_summary.csv) under the same held-out bearings and seeds. The new features raised source-only inner balanced accuracy from 71.84% to 73.89% across 20 inner splits, qualifying for an outer test. Outer accuracy then fell by 4.00 percentage points versus the selected model, so the feature change was rejected.

“Mean worst-bearing accuracy” takes the lowest per-bearing window accuracy within each fold and seed, then averages those 15 minima. It is not the single worst result across all 29 bearings. Source speed also matters: training the MLP on 1500 rpm alone yields 40.72% accuracy, or 45.50% with ClusterAlign. Including source 900 rpm raises these to 79.06% and 84.61%, respectively. The full gain cannot be attributed to ClusterAlign.

### Decisions by physical bearing

The table below is derived separately from the published [window predictions](results/bearing_cv/predictions.csv): for each seed and bearing, the class with the most votes among its 30 Test windows is selected. This post-hoc summary makes false alarms and missed faults visible. It is neither the reported window-level metric nor a production-calibrated alarm rule.

| Seed | Bearings correct | Healthy called faulty | Faulty called healthy |
|---|---:|---:|---:|
| 0 | 24/29 | 1/6 | 1/23 |
| 1 | 25/29 | 1/6 | 1/23 |
| 2 | 24/29 | 1/6 | 1/23 |

K002 is the healthy bearing called faulty and KI05 the faulty bearing called healthy in every seed. The three seeds reuse the same 29 bearings, rather than adding independent test units. Six healthy bearings cannot establish a plant false-alarm rate per hour.

![Balanced accuracy by fold](docs/img/paderborn_fold_balanced_accuracy.png)

### Difficult bearings

The selected model scores **0%, 1.11%, and 0%** on K002 (healthy), KA03 (outer), and KI05 (inner). An audit of 240 relevant MAT files found no duplicate SHA-256 files, nonfinite signal values, or obvious clipping plateaus. Official metadata supports the labels. In source-standardized feature space, the nearest source bearing for each is from another class; added periodicity, phase, and cross-sensor features did not resolve this. The evidence shows a representation failure, not proof that the labels are wrong or the classes are mathematically inseparable. See the [decision and hard-bearing audit](results/audit/final_decision.json).

## Reproduce

Obtain the MAT files from the [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) and place bearing directories under `data/raw/Paderborn/`. From this repository root:

```bash
python -m pip install -r requirements.txt
python scripts/prepare_paderborn_features.py
python scripts/run_bearing_cv.py
python -m unittest discover -s tests
```

Preparation writes `data/processed/paderborn_features_v2.csv`; the model reads it and defaults to `results/bearing_cv_new/`, leaving published outputs intact. The published [fold manifest](results/bearing_cv/manifest.json), [window predictions](results/bearing_cv/predictions.csv), and summaries support an audit. To rerun the physical-feature audit, run `prepare_waveform_cache.py`, `build_physics_features.py`, `screen_physics_features.py`, `evaluate_physics_features.py`, then `compare_feature_sets.py`. This needs raw MAT and waveform caches and writes to `results/audit/`; use a separate checkout. Early experiment batches and model weights are excluded. Saved local environment metadata lists Python 3.12.9, PyTorch 2.11.0+cu128, NumPy 2.5.5, pandas 3.1.1, and scikit-learn 1.9.1; `requirements.txt` is not a lockfile.

## Limits and source

Worst-bearing performance is far below the mean. There are only six healthy bearings, so grouped results are sensitive to individual devices. ClusterAlign first uses unlabeled recordings 1–10 from each new bearing at 900 rpm; the reported result does not apply directly where that collection step is unavailable. The new periodic features use downsampled 16 kHz signals and do not constitute a full 64 kHz high-frequency analysis. This is exploratory grouped cross-validation on public data inspected during development, not an external blind test or production deployment.

Data source and required citation: Lessmeier, C.; Kimotho, J. K.; Zimmer, D.; Sextro, W., *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems Using Motor Current Signals: A Benchmark Data Set for Data-Driven Classification*, European Conference of the PHM Society, 2016; Chair of Design and Drive Technology (KAt), Paderborn University, [Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter). The data is CC BY-NC 4.0; commercial use requires contacting the authors. Raw signals are not redistributed here.

## Related projects and license

[Cross-Machine](https://github.com/Jerry-ws/Cross-Machine) evaluates unseen machines; [Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) evaluates changed lighting. Original code is released under the [MIT License](LICENSE). Paderborn data remains under CC BY-NC 4.0; MIT does not cover the raw signals.
