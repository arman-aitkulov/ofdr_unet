# U-Net phase extraction for OFDR

Codes for simulating optical backscattering signals and extracting their phase in the context of optical frequency domain reflectometry (OFDR). A 1-D U-Net is trained to recover the phase perturbation applied to a fiber from its backscattering. The method is compared with the standard phase-ratio method.

The repository contains the full pipeline on simulated data:

1. Simulating an OFDR measurement of a fiber with a perturbed section,
2. training the U-Net on simulated signals,
3. testing it against the standard method.

## Method

### Simulation (`simulate_signal.py`, `all_functions.py`)

- Perturbation: a phase signal θ(t), the sum of 1–3 random tones (< 100 Hz,
  amplitude 0.01–0.94 rad), applied in the middle of a 10 m fiber.
- Processing: the beat signal is Fourier transformed to the spatial domain and cut
  into overlapping Tukey windows of 250 samples (which corresponds to 2 cm). Each window
  is transformed back, giving the local reference signal `b` and perturbed signal `b_pert`.

Each output file holds four 500 × 500 complex arrays (500 positions × 500 samples):
`b`, `b_pert`, the ideal ratio `exp(2jθ)` and the standard estimate `b_pert / b`.

### Network (`unet_functions.py`)

- Input: 4 channels (real and imaginary components of `b` and `b_pert`) normalized to [0, 1].
- 1-D encoder–decoder (3 strided-conv down / 3 transposed-conv up stages, 32 channels)
  with residual and long skip connections; ~59k parameters.
- Output: the perturbation phase for all 500 samples of the window.

**Benchmark:** the standard method, `angle(b_pert / b)`.

## Usage

```bash
pip install -r requirements.txt      # add cupy for GPU acceleration

# 1. simulate (one signal per run; repeat to build a dataset)
for i in $(seq 160); do python simulate_signal.py simulated_data/train; done
for i in $(seq 20);  do python simulate_signal.py simulated_data/test;  done

# 2. train  -> models/model_trained.sav, models/loss.png
python train_unet.py

# 3. test   -> RMSE of network vs standard method, plots in models/<model name>/
python test_unet.py
```

Run the scripts from the repository root.

- Runtime: the simulation is GPU-oriented (CuPy). Without a GPU it falls back to
  NumPy and takes ≈ 7 min per signal, so on CPU start with a small dataset.
- Model: `train_unet.py` saves the trained network to `models/model_trained.sav`,
  which `test_unet.py` loads.
- `test_unet.py` adds random noise (5–11 dB SNR) to the test signals.
