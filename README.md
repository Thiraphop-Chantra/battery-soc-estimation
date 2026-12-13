# Battery state-of-charge estimation

Estimating how full a lithium-ion cell is, its state of charge (SOC), from the voltage and
temperature measured while it discharges. Linear regression, support vector regression, a
feed-forward neural network and an LSTM are trained and compared on two ageing cells, under a split
that keeps neighbouring cycles apart and a test set that was opened once, after every model was
frozen.

**Paper.** [Cycle-Blocked Comparison of LR, SVR, ANN and LSTM for State-of-Charge Estimation of Li-Ion Cells Under Constant-Current Discharge](docs/paper.pdf), a write-up of this project in IEEE
conference format (8 pages).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/predicted_vs_measured.png">
  <img src="docs/figures/light/predicted_vs_measured.png" alt="Top: five hexbin panels of predicted against reference SOC with the identity line. Bottom: prediction error against minutes since load-on for B0005 cycles 21, 63, 105, 147 for SVR, ANN, LSTM and coulomb counting on a ±2.2 % axis." width="100%">
</picture>

<sub>Predicted against measured (reference) SOC on every test row: LR 3.21 %, SVR 0.29 %, ANN 0.24 %, LSTM 0.26 %, coulomb counting 0.37 % RMSE; and the error through the middle cycle of each test block</sub>

**Main result.** On 21,190 held-out samples (80 discharges spread
over the lives of both cells), the primary model, a feed-forward network that sees voltage and
temperature now and their changes over the last 10 minutes, estimates SOC with an RMSE
of **0.24 % SOC** (95 % interval 0.14–0.42), an MAE of
0.18 % SOC and a largest error of 1.59 % SOC. Errors are in
SOC percentage points. The model was chosen on validation data before the test set was opened.

## Highlights

- **No leakage by design.** Samples from neighbouring cycles are nearly identical, so the test set
  is whole blocks of cycles fenced by unused buffer cycles, every hyperparameter is tuned by purged
  cross-validation inside the training pool, and the code refuses to score the test set until it is
  opened, once.
- **History matters more than the algorithm.** Without history the same network reaches
  3.55 % SOC; with 10 minutes of it, 0.24 %.
- **The LSTM is not needed here.** On the raw 10-minute window the LSTM reaches
  0.26 % SOC and a plain MLP on the same window 0.32 %, level
  with the network on a few hand-made history features.
- **Reproducible.** The pipeline reruns from the raw files with fixed seeds, and every number in
  this README was read by code from the result files it wrote.

## Results on the test set

Both cells, every test sample. The intervals leave out one test block at a time.

| Model | Inputs | RMSE (% SOC) | 95 % interval | MAE | Largest error |
|---|---|---|---|---|---|
| **ANN** (primary) | history features | **0.24** | 0.14–0.42 | 0.18 | 1.59 |
| LSTM | raw window | 0.26 | 0.10–0.66 | 0.16 | 1.97 |
| SVR | history features | 0.29 | 0.20–0.41 | 0.20 | 1.54 |
| MLP | raw window | 0.32 | 0.24–0.44 | 0.25 | 1.93 |
| Coulomb counting (reference) | current, previous cycle's capacity | 0.37 | 0.22–0.63 | 0.22 | 2.66 |
| Linear regression | history features | 3.21 | 2.55–4.03 | 2.54 | 10.55 |
| SVR | instantaneous | 3.36 | 1.97–5.74 | 2.49 | 10.87 |
| ANN | instantaneous | 3.55 | 2.18–5.76 | 2.69 | 10.66 |
| Linear regression | instantaneous | 5.34 | 4.11–6.93 | 4.33 | 15.81 |

Adding the charge drawn since load-on to the history features (it is computed from the current, so
this is a sensitivity check rather than a result) brings the SVR to 0.18 % SOC
and the ANN to 0.23 %.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/accuracy.png">
  <img src="docs/figures/light/accuracy.png" alt="Left: test RMSE on a log scale per 10 % SOC band for LR, SVR, ANN, MLP and LSTM, with coulomb counting dotted. Middle: test RMSE per test block T1-T4. Right: for the temporal and cross-cell schemes, the main scheme&#x27;s model (hollow) and the scheme&#x27;s own model (filled) on the same rows, with coulomb counting as a dash." width="100%">
</picture>

<sub>Test RMSE by SOC band (ANN 0.34 % at 20-30 %, coulomb counting 0.59 % at 0-10 %), by test block, and outside the training data (ANN on T4 0.17 -&gt; 0.67 %)</sub>

Outside the conditions it was trained on, the error of the primary model grows:

- trained only on cycles up to 95 (early life), its error on the last
  test block grows from 0.17 to
  0.67 % SOC;
- trained on B0005 alone, it reaches 0.45 % SOC on
  B0007 (0.24 % when both cells are in training);
  trained on B0007 alone, 0.75 % on B0005
  (0.25 %).

## Data

Two cells, B0005 and B0007, of the battery data set of the NASA Ames Prognostics Center of
Excellence (Saha & Goebel, 2007), aged by repeated charges and discharges at 24 °C:
charged at 1.5 A to 4.2 V and held there until the current fell to
20 mA, then discharged at 2 A to
2.7 V (B0005) or 2.2 V (B0007). Each cell has
168 discharges; its capacity fades from 1.86 to
1.33 Ah in B0005 and from 1.89 to
1.43 Ah in B0007.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/data.png">
  <img src="docs/figures/light/data.png" alt="Left: voltage, current, temperature and reference SOC against time through discharge 80 of B0005, rests shaded, SOC falling in a straight line to 0 at the first sample below 2.7 V. Middle: voltage against reference SOC for cycles 1, 42, 84, 126, 168, the curve moving down as the cell ages. Right: capacity of both cells over 168 discharge cycles with life stages L1-L4, the 1.4 Ah end of life and triangles at the capacity jumps." width="100%">
</picture>

<sub>One discharge of B0005 (cycle 80), voltage against SOC over life, and capacity: B0005 1.86 to 1.33 Ah, B0007 1.89 to 1.43 Ah</sub>

The raw files are not in this repository. Download the "Battery Data Set" from the
[NASA PCoE data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
and copy `B0005.mat` and `B0007.mat` into `data/raw/`; `config/raw_data.sha256` holds the hashes of
the files the results were computed from.

> B. Saha and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data Repository, NASA Ames
> Research Center, Moffett Field, CA.

## Method

**Reference SOC.** In each discharge, the charge drawn since load-on, Q(t), is divided by that
cycle's own capacity C<sub>k</sub>, the charge delivered until the first loaded sample below
2.7 V: `SOC = 1 − Q/C_k`. Every cycle therefore runs from full to empty however much
the cell has aged; ageing shows up as state of health, not as SOC. The samples from load-on to that
point, 92,881 of the 100,570 discharge samples, are the ones modelled.

**Split.** The test set is four blocks of 10 consecutive cycles, one in the middle of
each stage of life (cycles 17–26, 59–68, 101–110 and
143–152 of both cells), each fenced by 5 unused cycles on both sides. The
other 88 cycles of each cell are the training pool, where every choice (window
length, inputs, hyperparameters, the primary model) was made by 4-fold
cross-validation over chunks of consecutive cycles, with the cycles next to each validation chunk
purged from training. Supplementary schemes test the frozen recipe outside its training range,
trained on early life only or on one cell only.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/split.png">
  <img src="docs/figures/light/split.png" alt="Strips over discharge cycles 1-168: main scheme (both cells), temporal scheme, the two cross-cell schemes per cell, and the main scheme&#x27;s four cross-validation folds; colours and hatches mark train, validation, test, buffer, purged and unused cycles." width="100%">
</picture>

<sub>The role of every cycle number: test blocks T1-T4 behind 5-cycle buffers, the training pool, the 4 purged CV folds and the supplementary schemes</sub>

**Inputs.** Voltage and temperature only: the load is a constant 2 A, so the
current says nothing about SOC. Three input sets:

- *instantaneous*: V and T at time t;
- *history features*: V and T at t and their changes over the last 75, 150, 300, 600 s
  (10 features); a sample never looks back past its own load-on;
- *raw window* (LSTM and MLP): V and T every 18.75 s over the last 10 minutes
  (33 steps).

The length of the window was chosen on validation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/inputs.png">
  <img src="docs/figures/light/inputs.png" alt="Left: voltage of one discharge against time since load-on with the look-back window shaded, circles at the feature lags and ticks at the raw-window grid. Right: validation RMSE on a log scale against the window length for LR, SVR and ANN; the chosen window is marked and longer, diagnostic-only windows are shaded." width="100%">
</picture>

<sub>What the models see: V and T now and their changes over the last 10 min (features) or every 18.75 s (raw window); W = 10 min chosen on validation</sub>

**Models.** Every search ran on the validation folds of the training pool only.

| Model | Search | Chosen |
|---|---|---|
| Linear regression (ridge) | 9 penalties | α = 10 |
| SVR, RBF kernel | grid of 9 C × 7 γ × 3 ε | C = 316.2, γ = 0.0316, ε = 0.1 |
| ANN (feed-forward) | Optuna TPE, 60 trials: 1–4 layers, widths 16, 32, 64, 128, 256, activations tanh, ReLU, SiLU | 3 × 128 ReLU, 400 epochs |
| LSTM | Optuna TPE, 60 trials: 1–2 layers, hidden sizes 16, 32, 64, 128 | 2 × 128, 200 epochs |
| MLP on the raw window (a control for the LSTM) | Optuna TPE, 60 trials | 2 × 128 SiLU, 400 epochs |

The reference is coulomb counting with the previous cycle's capacity: what a battery management
system could do without knowing the capacity of the cycle in progress.

**Evaluation.** RMSE, MAE and the largest error over every test sample, in SOC percentage points,
after clipping predictions to 0–100 %. The intervals are delete-one-block jackknife
intervals over the 4 test blocks, with a t distribution of 3 degrees of freedom.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), which also installs `Python 3.14`. Everything runs
on the CPU with fixed seeds.

```bash
uv sync
uv run pytest -q        # tests that need the data, the models or the results skip without them
```

**The test results without retraining.** The [release](https://github.com/Thiraphop-Chantra/battery-soc-estimation/releases/tag/v1.0) holds the frozen
models (`models/`), the processed data (`data/processed/`) and the result tables of every stage
(`results/`; the pipeline redraws the figures) as `artifacts.zip`, split into parts small enough
for a web upload. Download every part into the root of the repository, then:

```bash
cat artifacts.zip.0* > artifacts.zip          # join the parts (the release notes give its SHA-256)
unzip artifacts.zip                           # models/, data/processed/, results/
uv run soc-pipeline test                      # rescore the test set: it must reproduce results/test/
uv run soc-pipeline predict --mat path/to/B0005.mat --out predictions   # every model's SOC for a file
```

**Everything from the raw files.** In a fresh copy, with `B0005.mat` and `B0007.mat` in
`data/raw/`:

```bash
uv run soc-pipeline data           # read, check, label and split the data; statistics and figures
uv run soc-pipeline models         # the LR, SVR and ANN searches (hours on a CPU)
uv run soc-pipeline sequence       # the LSTM and MLP searches (more than a day on a CPU)
uv run soc-pipeline test --open    # open the test set, once, and score every frozen model
```

## Repository layout

```
src/soc_estimation/
  data/          read the .mat files, quality rules, SOC label, tables, split, statistics
  models/        inputs, LR, SVR, ANN, LSTM, searches, coulomb-counting reference, frozen models
  evaluation/    metrics, breakdowns, jackknife intervals
  testset/       the sealed test set: opening record, scoring, workbooks, predictions for new files
  figures/       every figure, in a light and a dark theme
  pipeline.py    the soc-pipeline command
tests/           unit and integration tests
results/split/   the role of every cycle in every scheme: train, validation fold, buffer, test
results/models/  every frozen model's inputs and hyperparameters, the primary model, the test plan
results/test/    the test-set tables: metrics, breakdowns, paired differences, seeds, model sizes
docs/            the paper, the slides and the figures of this README
```

Comments in the code name the pipeline's stages (S1: data, label and split; S2: linear
regression, SVR and ANN; S3: LSTM, MLP and the test set) and number its design decisions (D11,
D20 and so on) as the project's design notes record them.

## Slides

[`docs/slides.pdf`](docs/slides.pdf): the talk, 53 slides with the backups.

## Author

Thiraphop Chantra. Built with Python, pandas, scikit-learn, PyTorch, Optuna and matplotlib.

## Acknowledgements

The battery data come from the data repository of the NASA Prognostics Center of Excellence;
thanks to B. Saha and K. Goebel, who collected them, and to the repository for making them public.

## License

The code is under the MIT License (see [LICENSE](LICENSE)). The battery data belong to NASA and are
not included; `artifacts.zip` holds tables derived from them. Please cite Saha & Goebel (2007) if
you use either.
