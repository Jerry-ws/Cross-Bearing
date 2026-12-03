# Paderborn — Cross-bearing fault diagnosis

[繁體中文](README.md)

Vibration features vary across physical bearings. Hundreds of windows from one familiar bearing do not establish that a model can diagnose a new bearing. This study splits by physical bearing and classifies healthy, inner-ring, and outer-ring conditions on held-out bearings at 900 rpm.

An MLP over 76 signal features with unlabeled ClusterAlign reaches 84.61% window-level accuracy and 82.73% balanced accuracy across five folds × three seeds. Three bearings are almost entirely misclassified, a material limitation behind the average.

## Method and split

- Data unit: 29 usable physical bearings, six of them healthy. Each 64 kHz vibration recording yields three nonoverlapping windows of 65,536 samples. Windows from one bearing do not count as independent bearings.
- Split: five folds separated by physical bearing. Source training uses other bearings at 1500 and 900 rpm; the new bearings use 900 rpm recordings only. Recordings 1–10 from each new bearing are unlabeled adaptation data. Recordings 11–20 are held out for evaluation.
- Adaptation: ClusterAlign uses class centers from labeled source bearings to assign provisional labels to new-bearing windows, then updates the centers. If one class dominates or has too few samples, that round uses source supervision only. Evaluation recordings and labels do not enter training.
- Reporting: the same five folds run with three random seeds. Scores are computed for each held-out run before averaging. Window counts are not reported as independent bearing counts.

The selected model's 76 features use the vibration channel only. They include root mean square, peak, kurtosis, crest factor, and envelope-spectrum energy, peaks, and sidebands near inner- and outer-ring fault frequencies. Frequencies are expressed as multiples of shaft speed to compare recordings at different speeds. `prepare_paderborn_features.py` defines each feature. Later experiments tested cross-sensor vibration/current features, but they did not pass the source-bearing inner-validation gate and were not evaluated in the formal outer folds.

ClusterAlign uses cosine similarity to assign provisional labels and updates class centers for at most 10 iterations. Fine-tuning retains supervised source training and gradually adds provisional-label and same-class center-alignment terms, weighted 0.3 and 0.1. These terms ramp up over the first 40% of adaptation epochs. If any provisional class has fewer than six samples or one class exceeds 75%, that round uses source supervision only. The teacher keeps 99% of its previous parameters and incorporates 1% of the updated model parameters at each step.

## Results

| Method | Accuracy | Balanced accuracy | Mean worst-bearing accuracy |
|---|---:|---:|---:|
| 76-feature MLP, no adaptation | 79.06% | 77.04% | 24.67% |
| 76-feature MLP + ClusterAlign | 84.61% | 82.73% | 34.44% |
| 76-feature MLP + MMD | 80.24% | 78.53% | 26.89% |
| New physical features + ClusterAlign | 80.61% | 79.09% | 20.44% |

The first three rows come from the [five-fold summary](results/bearing_cv/summary.csv); the new-feature result is in the [outer audit](results/audit/physics_formal_summary.csv) under the same held-out bearings and seeds. The new features raised source-only inner balanced accuracy from 71.84% to 73.89% across 20 inner splits, qualifying for an outer test. Outer accuracy then fell by 4.00 percentage points versus the selected model, so the feature change was rejected.

“Mean worst-bearing accuracy” takes the lowest per-bearing window accuracy within each fold and seed, then averages those 15 minima. It is not the single worst result across all 29 bearings. Source speed also matters: training the MLP on 1500 rpm alone yields 40.72% accuracy, or 45.50% with ClusterAlign. Including source 900 rpm raises these to 79.06% and 84.61%, respectively. The full gain cannot be attributed to ClusterAlign.

### Decisions by physical bearing

The table below is derived separately from the published [window predictions](results/bearing_cv/predictions.csv): for each seed and bearing, the class with the most votes among its 30 Test windows is selected. This post-hoc summary makes false alarms and missed faults visible. The reported model scores remain window-level metrics; this vote is not a production-calibrated alarm rule.

| Seed | Bearings correct | Healthy called faulty | Faulty called healthy |
|---|---:|---:|---:|
| 0 | 24/29 | 1/6 | 1/23 |
| 1 | 25/29 | 1/6 | 1/23 |
| 2 | 24/29 | 1/6 | 1/23 |

K002 is the healthy bearing called faulty and KI05 the faulty bearing called healthy in every seed. The three seeds reuse the same 29 bearings, rather than adding independent test units. Six healthy bearings cannot establish a plant false-alarm rate per hour.

![Balanced accuracy by fold](docs/img/paderborn_fold_balanced_accuracy.png)

### Difficult bearings

The selected model scores 0%, 1.11%, and 0% on K002 (healthy), KA03 (outer), and KI05 (inner). An audit of 240 relevant MAT files found no duplicate SHA-256 files, nonfinite signal values, or obvious clipping plateaus. Official records support the labels. In source-standardized feature space, the nearest source bearing for each is from another class; added periodicity, phase, and cross-sensor features did not resolve this. The current features do not distinguish these bearings reliably. This does not establish that the labels are wrong or that the classes are physically inseparable. See the [decision and hard-bearing audit](results/audit/final_decision.json).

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

Data source and required citation: Lessmeier, C.; Kimotho, J. K.; Zimmer, D.; Sextro, W., Condition Monitoring of Bearing Damage in Electromechanical Drive Systems Using Motor Current Signals: A Benchmark Data Set for Data-Driven Classification, European Conference of the PHM Society, 2016; Chair of Design and Drive Technology (KAt), Paderborn University, [Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter). The data is CC BY-NC 4.0; commercial use requires contacting the authors. Raw signals are not redistributed here.

## Related projects and license

[Cross-Machine](https://github.com/Jerry-ws/Cross-Machine) evaluates unseen machines; [Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) evaluates changed lighting. Original code is released under the [MIT License](LICENSE). Paderborn data remains under CC BY-NC 4.0; MIT does not cover the raw signals.
