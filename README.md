# PANTHER reproduction

Reproduction of the training-accuracy and energy results of *PANTHER: A Programmable Architecture for Neural Network Training Harnessing Energy-efficient ReRAM* (Ankit et al., IEEE Transactions on Computers 69(8), 2020, doi:10.1109/TC.2020.2998456):

| Paper result | What is reproduced | Where |
|---|---|---|
| Fig. 9: bit-sliced weights, saturation and Top-5 accuracy vs CRS interval | all 16 runs (3/4/5/6 bits per slice x CRS every 64/1,024/4,096/50,048 examples) + float baseline, VGG-16 / CIFAR-100, 78,200 steps | `fig9_pilot/` |
| Sec. 7.8: ReRAM endurance (paper assumes 5 % conductance change per batch) | measured per-slice cell writes during a full 5-bit, CRS 1,024 run | `fig9_pilot/count_writes.py`, `fig9_pilot/plot_endurance.py` |
| Fig. 11 / 12: per-layer energy vs Base(digital), Base(mvm), Base(opa/mvm) | PUMA simulator runs for every Table 4 layer, recomputed and plotted | `fig11/` |

Not reproduced: Fig. 10, 13, 14, 15 (reasons in [Not reproduced](#not-reproduced)). Work beyond the paper: [Beyond the reproduction](#beyond-the-reproduction).

## Layout

```
fig9_pilot/   PyTorch reimplementation of the authors' TensorFlow simulator, training, Colab batch runner, plots
fig11/        PUMA compiler + simulator pipeline (Colab CPU), energy recompute, plots
scripts/pipeline_diagram.py   draws images/pipeline.png (reproduction pipeline)
colab_resume.sh   start or resume the current Colab job after a runtime is recycled
puma_repro/   early Docker attempt at the PUMA MLP simulation (kept for reference, superseded by fig11/)
data/author_fig9/paper_fig9_digitized.json   the paper's Fig. 9 curves digitized from the figure
data/fig11/paper_fig12_digitized.json        the paper's Fig. 12 bars digitized from the figure
data/fig11/bars_dynamic.json                 Fig. 11/12 bars written by recompute.py --no-leakage --json (input of plot.py, fig14b.py)
data/endurance/writes_b5_crs1024.json       per-slice cell-write counts of the full 5-bit, CRS 1,024 run
results/fig9/runs/<run>/log.jsonl            training log of every Fig. 9 run (one JSON row per 500 steps)
results/fig11/sim/<layer>-<config>/          PUMA simulator output per layer and constant set (harwdare_stats.txt, energy.json)
images/*_repro.png, author_data_fig9.png, pipeline.png   our plots (the paper's figures are not distributed)
```

## Environment

| Part | Platform | Software |
|---|---|---|
| Fig. 9 training (16 runs + 3 extra seeds + float + write-count run) | Google Colab, NVIDIA L4 (22 GiB, driver 580.82.07), Xeon 2.20 GHz 12 cores, 52 GB RAM, Ubuntu 24.04 | Python 3.13, torch 2.14.1+cu130, torchvision 0.29.1, numpy 2.4.6, CUDA 13.0, cuDNN 9.29; TF32 for convolutions on (PyTorch default), TF32 matmul off |
| Fig. 11/12 simulation | Google Colab CPU runtime | PUMA compiler `7c72869`, PUMA simulator `training` @ `244e5c7`, Python 2.7 env with numpy 1.16.2 (built by `fig11/toolchain.sh`) |
| Analysis, plots, unit tests | macOS (Apple Silicon) | Python 3.12, `requirements.txt` |

Each training run takes about 2.2 h on the L4 (Adam, lr 1e-4, batch 64, 78,200 steps = 100 epochs, VGG-16, CIFAR-100). Runs started after commit `d9057ab` also append the live environment (commit, versions, numeric flags) to `RUN_DIR/env.jsonl`.

## Dependencies

- Training / analysis: `pip install -r requirements.txt` (torch 2.15.0, torchvision 0.29.2, numpy 2.5.5, matplotlib 3.11.2, pillow 13.0.0; pillow is used by the digitizers and `fig14a/b.py`). Colab used the torch/numpy versions in the table above; results do not depend on the minor version.
- Simulator: `fig11/toolchain.sh` clones and builds both PUMA repositories at the pinned commits and creates the Python 2.7 env; needs `git`, a C++ compiler and network access (about 10 min on Colab).

## Build

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # analysis + training
bash fig11/toolchain.sh                                               # on a Colab/Linux VM: PUMA compiler + simulator under /content
python fig9_pilot/test_slicing.py && python fig9_pilot/test_author.py # optional unit tests of the gradient filter
```

## Dataset / trace

- CIFAR-100, python version (`cifar-100-python.tar.gz`, https://www.cs.toronto.edu/~kriz/cifar.html), extracted to `DATA_DIR/cifar-100-python`; 50,000 training images, standard augmentation in `fig9_pilot/pilot.py`. Not distributed here.
- Authors' per-step Fig. 9 logs: [Aayush-Ankit/puma-tensorflow](https://github.com/Aayush-Ankit/puma-tensorflow) commit `9ff475e`, directory `extractedsimulationdata/` (removed at HEAD). About 150 MB, so not copied; check out that commit and pass the directory to `plot_fig9.py --author`.
- Fig. 11/12 has no dataset: the simulator runs the authors' single-layer benchmarks for the layers of paper Table 4 with random inputs; its outputs are in `results/fig11/sim/`.
- The paper's figures (`images/fig09.png`, `fig12.png`, `fig14.png`) are inputs of the digitizers but are not distributed (copyright); the digitized values are (`data/author_fig9/`, `data/fig11/`).

## Configuration

- Fig. 9 run: `train_author.py DATA_DIR --out RUN_DIR --bits {3,4,5,6,float} --crs EXAMPLES [--seed N]`; the run name `b<bits>_crs<examples>[_s<seed>]` encodes the whole configuration. Fixed: 16-bit weights as 8 slices (authors' public setting), Adam lr 1e-4, batch 64, 78,200 steps, log every 500 steps, saturation sampled every 97 steps. Every run has a `config.json` in the format `train_author.py` writes: 5 are the original files (b4_crs64, b4_crs1024, b5_crs64, b5_crs1024, float); the other 16 were rebuilt from the run name and `log.jsonl` (log interval 500, last step 78,200) because their originals could not be fetched; rebuilding the 5 originals the same way gives identical files.
- Fig. 11 constant sets: `panther`, `digital`, `cmosOP` (shipped with the simulator) and `digital104` (CMOS MVM at Fig. 1's 10.4x); layer sizes from paper Table 4 in `fig11/sim_*.sh`.
- Energy recompute: `recompute.py --no-leakage` (dynamic only, as reported), `--fig12` the digitized bars used for the one fitted constant, `--root` the simulator output directory.

## Reproduction procedure

Every command below runs from the repository root. Steps 1-2 need hours of GPU/CPU; steps 3-5 reproduce every plot and number from the committed results in under a minute.

1. Fig. 9 training (GPU): for bits in 3 4 5 6 and crs in 64 1024 4096 50048: `python fig9_pilot/train_author.py DATA_DIR --out runs/b${bits}_crs${crs} --bits $bits --crs $crs`; plus `--bits float --out runs/float`, seeds `--seed 1/2` for `b4_crs50048` and `--seed 1` for `b5_crs50048`, and `python fig9_pilot/count_writes.py ...` for the write-count run. On Colab use `fig9_pilot/colab_batch.py` / `colab_resume.sh`.
2. Fig. 11/12 simulation (CPU): `bash fig11/toolchain.sh; bash fig11/sim_mlp.sh; bash fig11/sim_conv.sh; bash fig11/sim_layers.sh` (each sim saved by `save_one.sh`); collect into a directory laid out like `results/fig11/sim/`.
3. Fig. 9 plot: `python fig9_pilot/plot_fig9.py results/fig9/runs images/fig9_repro.png --float results/fig9/runs/float --paper data/author_fig9/paper_fig9_digitized.json`
4. Fig. 11/12 energy: `python fig11/recompute.py --root results/fig11/sim --no-leakage --json data/fig11/bars_dynamic.json` (prints the gates and every checked number; output equals the committed JSON), then `python fig11/plot.py data/fig11/bars_dynamic.json images/fig11_repro.png` and `python fig11/plot.py data/fig11/bars_dynamic.json images/fig12_repro.png --batch 64 --paper data/fig11/paper_fig12_digitized.json`
5. Sec. 7.8 endurance: `python fig9_pilot/plot_endurance.py data/endurance/writes_b5_crs1024.json images/endurance_repro.png`

`recompute.py` defaults `--root` to our own Google Drive working copy (`~/Library/CloudStorage/GoogleDrive-*/*/panther_runs/fig11`); always pass `--root results/fig11/sim` in a clone. `fig11/fig14a.py` and `fig14b.py` additionally need the paper's Fig. 14 image at `images/fig14.png` (not distributed). `images/pipeline.png` is drawn by `python scripts/pipeline_diagram.py`.

## Fig. 9

### Model

`fig9_pilot/author.py` reimplements the authors' public simulator ([Aayush-Ankit/puma-tensorflow](https://github.com/Aayush-Ankit/puma-tensorflow)) in PyTorch: weights stay in float, and the sliced storage only filters the gradient. The raw gradient is added slice by slice (8 slices, 2 value bits each = 16-bit weights as in the repo), the part that saturates a slice is lost, and carry resolution (CRS) rewrites the slices from the current weights every CRS interval. Training: Adam, lr 1e-4, batch 64, 78,200 steps (100 epochs). `fig9_pilot/test_author*.py` check the filter against hand-derived cases and against the integer version it replaced.

Saturation is reported two ways: over all tensors (`saturated`) and with the authors' statistic (`saturated_author`). The authors count tensor size with `tf.size(..., out_type=tf.float16)`, which overflows above 65,504 elements, so large tensors contribute 0; the paper's curves match this statistic.

### Run

```sh
pip install -r requirements.txt
# CIFAR-100 (python version) under DATA_DIR/cifar-100-python
python fig9_pilot/train_author.py DATA_DIR --out runs/b4_crs1024 --bits 4 --crs 1024
python fig9_pilot/train_author.py DATA_DIR --out runs/float --bits float
```

Re-running the same command resumes from the checkpoint; data order and dropout depend only on (seed, step), so a resumed run equals an uninterrupted one. A run takes about 2.2 h on an NVIDIA L4.

On Colab, `fig9_pilot/colab_batch.py` runs several configs in sequence and mirrors each run to Google Drive; run names are `b<bits>_crs<examples>[_s<seed>][_writes]` (`_writes` = `count_writes.py`). `colab_resume.sh` restarts the batch on a fresh runtime from the Drive checkpoints.

### Plot

```sh
python fig9_pilot/plot_fig9.py results/fig9/runs images/fig9_repro.png --float results/fig9/runs/float \
    --paper data/author_fig9/paper_fig9_digitized.json   # or --author DIR for the authors' raw logs
```

`images/author_data_fig9.png` is the Fig. 9 layout drawn from the authors' raw per-step logs (`9ff475e`, 100-step means): `python fig9_pilot/plot_author_fig9.py AUTHOR_DIR images/author_data_fig9.png`, AUTHOR_DIR = `extractedsimulationdata/` of that commit.

`--paper` overlays the curves digitized from the paper's figure (`digitize_fig9.py`); `--author` overlays the authors' per-step logs from puma-tensorflow commit `9ff475e` (`extractedsimulationdata/`, removed at HEAD). Our saturation curves are drawn as an 8-point (4,000-step) moving mean (`--smooth`, 1 = raw): a logged value averages only ~6 samples of its 500-step window, at CRS phases that drift between windows, which shows up as a saw-tooth that the authors' per-step logs do not have. Accuracy is drawn as logged (full 500-step means).

### Result

Top-5 training accuracy at step 78,000, authors' log (`9ff475e`, 500-step mean) / ours:

| bits | CRS 64 | CRS 1,024 | CRS 4,096 | CRS 50,048 |
|---|---|---|---|---|
| 3 | 6.1 / 6.1 | 6.2 / 6.1 | 6.1 / 6.1 | 6.5 / 6.8 |
| 4 | 98.7 / 98.7 | 25.9 / 25.5 | 8.9 / 9.0 | **8.5 / 14.6** |
| 5 | 98.6 / 98.7 | 98.3 / 98.4 | 88.4 / 88.5 | 47.2 / 46.5 |
| 6 | 98.7 / 98.7 | 98.8 / 98.6 | 98.4 / 98.5 | 87.0 / 86.9 |

Float baseline: Top-1 85.4 %, Top-5 98.7 %. It is drawn in every accuracy panel; at CRS 50,048 it shows that 6 bits stop at 87 % because of the long CRS interval, not because of the model. Saturation after step 50k matches within 0.1 percentage points for 4/5/6 bits (3 bits: within 1.2).

The one outlier, 4 bits at CRS 50,048, is a configuration at a tipping point; it agrees in kind (training fails, against 87 % for 6 bits), not in value. Three seeds of the same code, against the authors' run:

| run | Top-5 @ 20k | @ 40k | @ 78k | Slice 0-3 saturation after 50k |
|---|---|---|---|---|
| authors (`9ff475e`) | 11.8 | 8.9 | 8.5 | 12.7 % |
| seed 0 | 20.0 | 15.3 | 14.6 | 10.3 % |
| seed 2 | 19.0 | 14.7 | 23.4 | 7.9 % |
| seed 1 | 18.6 | 23.5 | 29.3 | 7.7 % |

- The seed spread (14.6 - 29.3) is larger than any gap between us and the authors in the other 15 configurations (at most 0.7, Top-5 at 78k, all at seed 0), so the code is not the cause.
- The other partly trained configuration, 5 bits at CRS 50,048, is seed-sensitive too. Seed 0 follows the authors' run at every checkpoint, seed 1 ends 23 points higher:

| 5 bits, CRS 50,048 | Top-5 @ 20k | @ 40k | @ 78k | Slice 0-3 saturation after 50k |
|---|---|---|---|---|
| authors (`9ff475e`) | 37.5 | 40.6 | 47.2 | 5.1 % |
| seed 0 | 37.7 | 39.7 | 46.5 | 5.1 % |
| seed 1 | 45.3 | 56.4 | 70.4 | 4.6 % |

  So the close match of single runs holds for this code and seed, and configurations that end between failure and the float baseline vary by tens of points with the seed. Their Fig. 9 values (both CRS 50,048 columns at 4 and 5 bits) are one draw each, in the paper and here. Configurations near 98 % or near chance were not re-run with other seeds.
- Across the four runs, more saturation goes with lower accuracy. With 4 bits a slice holds few updates and CRS clears it only every 782 batches, so slices fill up between resolves; a saturated cell drops its share of the update, the weights learn less, and the next window saturates more. Small differences before step 20k are amplified.
- The authors' run is the most saturated of the four and lies outside our three seeds. Whether it is an unlucky draw or an unpublished setting that raises saturation slightly cannot be told apart with three seeds.

## Fig. 11 / 12

### Pipeline (Colab CPU)

1. `fig11/toolchain.sh`: builds the PUMA compiler ([illinois-impact/puma-compiler](https://github.com/illinois-impact/puma-compiler) `7c72869`) and simulator ([Aayush-Ankit/puma-simulator](https://github.com/Aayush-Ankit/puma-simulator) `training` branch @ `244e5c7`) with a Python 2.7 env.
2. `fig11/sim_mlp.sh`, `fig11/sim_conv.sh`, `fig11/sim_layers.sh`: simulate each layer of paper Table 4 with the authors' constant sets `panther`, `digital`, `cmosOP`, plus `digital104` (CMOS MVM energy at Fig. 1's 10.4x instead of the shipped 4.17x). Conv layers are simulated at batch 1, 2 (and 4, 16 as a check) and extrapolated linearly to the E x F output positions of Table 4. Each finished sim is saved to Drive at once (`save_one.sh`).
3. `fig11/recompute.py`: recomputes energy from access counts x pJ per access, with three gates (recompute == simulator; `digital104` from `digital` counts == simulated; batch-linear extrapolation predicts batch 4/16 within 1 %), and fits the unpublished Base(mvm) serial read/write cost to the paper's Fig. 12. `--no-leakage` gives dynamic energy only; `--json` writes the bars. Reads Drive by default; `--root results/fig11/sim` reads the committed copy.
4. `fig11/digitize_fig12.py`: reads every bar of the paper's Fig. 12 image (`images/fig12.png`) segment by segment into `data/fig11/paper_fig12_digitized.json` (y from the 10 gridlines, residual 0.05 px; one pixel = 0.03 units; bars the paper cuts at 4.5 are flagged).
5. `fig11/plot.py BARS.json fig11.png [--batch 64] [--paper data/fig11/paper_fig12_digitized.json]`: the paper's layout; `--batch 64` amortizes the read/write over a mini-batch (Fig. 12); `--paper` marks each bar's paper total.

### How the unpublished parts are validated

PANTHER and Base(digital) have no fitted parameter. Base(mvm) and Base(opa/mvm) share one, the serial read/write energy per 128 x 128 crossbar block, which the public configs do not contain. The paper's only per-bar data is the Fig. 12 image (the image printed as Fig. 11 is the same picture), so:

1. Fit the constant on Fig. 12 alone, and only on the segment it controls: the blue read/write segments of the 10 Base(mvm) bars tall enough to read (>= 0.1). Result 3.08 uJ per block (106x the shipped crossbar read + write). 9 of the 10 segments land within 0.05 of the paper; Dense15 is 0.37 vs 0.48 (its Table 4 size differs from the authors' benchmark, below).
2. Check every other Fig. 12 segment and total, which the fit does not touch.
3. Draw Fig. 11 with the same constant and check it against the numbers the paper's text gives for Fig. 11 (SGD, batch 1), also not used in the fit.

### Result (dynamic energy, normalized to PANTHER)

| Check | Ours | Paper | Used in fit |
|---|---|---|---|
| Fig. 12 read/write segments | within 0.05 for 9 of 10 bars | image | yes |
| Fig. 12 Base(mvm) totals, MLP L1 / L2-4 | 2.20 / 1.67 | 2.15 / 1.58 | no |
| Fig. 12 Base(mvm) totals, VGG conv | 1.17 - 1.62, each within 0.07 | 1.13 - 1.61 | no |
| Fig. 12 Base(mvm) totals, VGG FC (Dense14-16) | 1.66 / 1.50 / 1.66 | 1.64 / 1.61 / 1.67 | no |
| Fig. 12 Base(opa/mvm) OPA minus Base(mvm) OPA, VGG L1/2/3/4/5/7/10/11/13 | 0.38 / 0.06 / 0.03 / 0.03 / 0.03 / 0.08 / 0.18 / 0.18 / 0.79 | 0.37 / 0.06 / 0.06 / 0.03 / 0.03 / 0.09 / 0.20 / 0.20 / 0.82 | no |
| Fig. 12 Base(opa/mvm) totals, VGG conv | 1.20 - 2.41 | 1.16 - 2.43 (text: 1.22 - 2.45x) | no |
| Fig. 12 Our Design segments | OPA within 0.03, MTVM 0.07, MVM 0.10 (first layers), Other 0.14 (MLP) | image | no |
| Fig. 11 text, Base(digital), all layers | 7.00 - 8.05x | 7.01 - 8.02x | no |
| Fig. 11 text, Base(mvm), FC layers | 32.5 - 54.8x (Dense15: 24.9x) | 31.03 - 54.21x | no |
| Fig. 11 text, Base(mvm), conv layers | 1.30 - 30.4x | 1.47 - 31.56x | no |
| Batch 1,024 | 1.15 - 1.21x; first layers 1.37 - 1.42x | ~1.18x | no |

Remaining differences:

- Other segment: the paper's is larger in Base(digital) for the MLP and VGG L1-L5 (0.54 - 0.85 vs 0.08 - 0.25) and in Our Design for the MLP (0.20 vs 0.07). These Base(digital) bars are cut at 4.5 in the paper, so their totals cannot be checked; the 7 - 8x range from the text agrees.
- First layers at batch 1,024 stay above ~1.18x: without MTVM, the read/write and CMOS OPA make up a larger share of the layer.

## Sec. 7.8: endurance

`fig9_pilot/count_writes.py` trains exactly like `train_author.py` and counts, per slice, every cell whose digit changes (updates and carry resolution). The full 5-bit, CRS 1,024 run reproduces the training log of the plain run row for row (all 157 logged rows equal except wall time). `fig9_pilot/plot_endurance.py` turns the counts into a lifetime under the paper's workload (endurance 1e9 writes; 1,000 trainings a year x 100 epochs x 1M examples, batch 64; lifetime halved for failed trainings):

| slice (0 = LSB) | 0 | 1 | 2 | 3 | 4 | 5 | 6-7 |
|---|---|---|---|---|---|---|---|
| mean conductance change per batch | 4.66 % | 4.18 % | 3.11 % | 1.74 % | 0.60 % | 0.07 % | < 0.01 % |
| cells written per batch (incl. CRS) | 80 % | 74 % | 59 % | 37 % | 16 % | 2.7 % | < 0.3 % |
| lifetime, wear = conductance change (paper's rule) | 6.9 y | 7.7 y | 10.3 y | 18 y | 53 y | 470 y | > 8,000 y |
| lifetime, every write is one cycle | 0.40 y | 0.43 y | 0.54 y | 0.87 y | 2.0 y | 12 y | > 120 y |

- The paper's 5 % per batch matches the most-written slice (4.66 %), and its rule gives 6.9 years against the paper's "about 6".
- If every write costs one endurance cycle, slices 0-3 last under a year: the low slices the paper flags as the weak point ("redundancy in low slices") limit the chip. The paper's rule, wear in proportion to the conductance change, is its assumption; it gives no source for it.
- The run uses the authors' public setting (5 bits in every slice); the paper's text slices 32-bit weights as 44466555.

## Not reproduced

| Paper result | Why |
|---|---|
| Fig. 10 (mixed slice widths) | no energy model for heterogeneous slicing in the paper or in the authors' simulator |
| Fig. 13 (execution time per phase) | the public simulator does not report per-phase cycle counts |
| Fig. 15 (vs GPU) | needs the paper's RTX 2080-Ti; we only had a Colab L4 |
| Fig. 14 (Variant #2 / #3 storage density and energy) | analyzed (`fig11/fig14a.py`, `fig14b.py`, plots `images/fig14a_repro.png`, `fig14b_repro.png`) but cannot be matched without undocumented parameters; below |

### Why Fig. 14 cannot be matched

Both panels depend on a parameter or model the paper does not give, so any match would be a fit to the curve being checked, not a reproduction. We report the analysis, not a reproduction.

(b) energy ratio vs batch: `fig14b.py` digitizes the curve. It is 1 + c / batch with c = 2,273 at all eight batch sizes from 64 to 8,192 (each point's c within 2,240 - 2,318): Variant #3 pays one commit per batch (read the third crossbar copy, write the two working copies) worth about 2,273 examples of outer-product updates. The form is reproduced. The commit cost is not stated in the paper. Our constants, OPA per example per 128 x 128 block from the simulator (11.37 nJ) and the read/write constant fitted to Fig. 12 (3,083 nJ per block), give c = 271 (one read + write) or 542 (two writes), 8.4x or 4.2x below the paper. Matching would need a free commit constant fitted to the very curve being checked.

(a) storage density vs batch (no area numbers in the paper): `fig14a.py` digitizes the curve. It starts at 1.50 at batch 64, which is 3 crossbar copies (Variant #3) over 2 (Variant #2) with almost no buffer, and crosses 1 near batch 800. It is a straight line in log2(batch) (ratio = 2.42 - 0.149 log2 B, max error 0.028, 2 px). A Variant #2 shared memory that grows linearly with the batch gives 3 / (2 + qB): best fit max error 0.14, wrong shape (flat, then steep). With the public PUMA area constants (crossbar, ADC, DAC, sample-and-hold per crossbar; eDRAM 0.086 mm2 per 64 KB), even the smallest buffer (one input and one gradient vector per 128 x 128 block per example) against the largest crossbar copy puts the crossover at batch 15, not ~800. The paper's area model is neither linear in the batch nor based on the public constants, and it is not described.

## Settings inferred, not stated by the authors

Reported as inferred and validated against the paper, never as the authors' settings:

- Fig. 9 uses the authors' saturation statistic (float16 tensor size, above).
- Fig. 11 energies are dynamic only: with leakage, Dense15 (66 tiles) drops to 5.6x vs Base(digital), outside the paper's range; without, every layer falls inside it.
- Base(digital) uses Fig. 1's 10.4x CMOS/ReRAM MVM energy ratio; the shipped constants use 4.17x and give only 3.3 - 3.6x.
- Base(mvm) read/write: one constant per crossbar block, fitted to the paper's Fig. 12 read/write segments (above).
- Base(opa/mvm) OPA (conv layers): ReRAM MVM energy (CMOS OPA x 35.10 / 37.28, Sec. 7.3) plus, for every example, a serial write of the layer gradient dH into crossbars. Sec. 5.4.3 states the mechanism (PipeLayer computes the weight gradient by MVM with dH as the convolution kernel, so dH must be written into a crossbar); the layout is ours: dH as a kernel of E x F rows by M columns, ceil(EF / 128) x ceil(M / 128) blocks at the read/write constant fitted above, not amortized over the batch because dH differs per example. No new parameter. The layout explains the pattern: late layers with E x F = 1 or 4 still occupy a full block per 128 output channels, while their own work is tiny (L13 +0.79, L10/L11 +0.18); Conv1 has 1,024 positions (8 blocks, +0.38). Every conv layer lands within 0.03 of the paper's extra OPA (one image pixel). FC layers: the paper draws Base(opa/mvm) equal to Base(mvm) (PipeLayer's method is conv only), and so do we.
- First layer of each network (MLP L1, VGG L1) has no MTVM: there is no error to propagate to the input. The paper's Fig. 12 draws no MTVM there; the authors' single-layer benchmarks always run it, so `recompute.py` removes that segment (its buffer traffic stays in Other). This moves VGG L1 Base(mvm) from 1.17x to 1.37x (paper 1.30x) and MLP L1 to 2.20x (paper 2.15x).
- Conv2 input channels C = 32 as Table 4 states (its weight size, 0.035 MB = 32 x 64 x 9 x 2 B, agrees), although VGG-16's Conv1 outputs 64.

## Beyond the reproduction

Work the paper does not contain or does not document, with pointers:

- Sec. 7.8 endurance experiment: the paper only assumes 5 % conductance change per batch; we designed and ran a measurement of per-slice cell writes over a full training (`count_writes.py`, [Sec. 7.8](#sec-78-endurance)), and showed that a write-counting wear model shortens the lifetime of slices 0-3 to under a year.
- Base(opa/mvm) mechanism: the paper's extra OPA energy is explained by a per-example serial write of dH into crossbars (Sec. 5.4.3), with no new parameter; every conv layer within 0.03 ([Settings inferred](#settings-inferred-not-stated-by-the-authors)).
- First-layer MTVM removal: the authors' benchmarks run MTVM on the first layer, which has no error to propagate; removing it moves VGG L1 to the paper's value (same section).
- Dense15 size issue: Table 4 gives Dense15 as 4096 x 4096 while the authors' benchmark is 4096 x 512; the likely cause (not verified) of the one read/write segment outside 0.05 and the low Dense15 Fig. 11 ratio.
- Leakage vs dynamic energy: with leakage Dense15 (66 tiles) falls outside the paper's range; dynamic-only fits every layer, so the paper's figures are dynamic energy (inferred).
- Seed sensitivity: three seeds of 4-bit and two of 5-bit at CRS 50,048 show that configurations between failure and the float baseline vary by tens of points, which explains the one Fig. 9 outlier ([Fig. 9 Result](#result)).
- Float baseline: not in the paper; separates the effect of the CRS interval from the model's own accuracy limit.
- Authors' saturation statistic: identified the float16 `tf.size` overflow that makes large tensors count 0 ([Fig. 9 Model](#model)).
- Fig. 12 fit protocol: one constant fitted on one segment type, every other segment and the Fig. 11 text numbers held out ([validation](#how-the-unpublished-parts-are-validated)).
- Fig. 14 analysis: functional form of (b) recovered and its constant compared; (a) shown to be incompatible with a linear buffer model and the public area constants ([Why Fig. 14 cannot be matched](#why-fig-14-cannot-be-matched)).
- Paper discrepancies: list below.

## Discrepancies found in the paper

- The image printed as Fig. 11 equals Fig. 12 and matches batch-64 energies, not the SGD text (31 - 54x for FC layers).
- PANTHER MVM energy +12.8 % over ReRAM MVM in the simulator constants, +17.5 % in the text.
- Text says 32-bit weights with slicing 44466555; the public simulator and configs use 16-bit weights, 2 bits x 8 slices.
- Dense15 / Dense16 of Table 4 (4096 x 4096, 4096 x 100) differ from the authors' benchmarks (4096 x 512, 4096 x 10).
- CRS interval: Fig. 9 titles count examples, the text counts steps; the authors' code counts batches of 64 (= examples / 64).
