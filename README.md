# Nexus AI Sub Nano

Tiny MNIST digit models (not an LLM) rebuilt from the winning seeds in
[fitzyracing1/subbit-seeds](https://github.com/fitzyracing1/subbit-seeds),
using the [subbit](https://github.com/fitzyracing1/subbit) codec (weights
stored as PRNG seeds plus a few scale bits, under 1 bit per weight).

This package ships the three winning models as compact `.sbl1` files. At load
time it rebuilds every weight matrix from those seeds and quantized scales.
Biases are stored as fp16. Nothing else about the weights is kept.

The models were encoded from the same 784-256-128-10 MLP used in the seed
sweep (235,146 parameters; fp32 test accuracy 97.86%), then fine-tuned for
600 steps with the seeds frozen, matching the sweep. Re-scoring the packed
files on the official MNIST test set reproduces the [leaderboard](https://github.com/fitzyracing1/subbit-seeds/blob/main/LEADERBOARD.md)
accuracies exactly.

| setting | base seed | block | file size | stored size | bits / weight | test accuracy | leaderboard |
|---|---|---|---|---|---|---|---|
| 0.53 | 1587 | 32 | 15,607 bytes | 15,532 bytes (124,256 bits) | 0.52842 | **97.01%** | 97.01% |
| 0.28 | 117 | 64 | 8,271 bytes | 8,196 bytes (65,568 bits) | 0.27884 | **94.69%** | 94.69% |
| 0.09 | 407 | 256 | 2,770 bytes | 2,694 bytes (21,552 bits) | 0.09165 | **88.04%** | 88.04% |

"Stored size" is the exact subbit accounting (seed indices, scale bits,
per-tensor headers, and fp16 biases). The on-disk file is that payload plus a
short container header (about 75 bytes).

It also ships three tiny seed-coded models that recover garbled IPv4 addresses
from synthetic corrupted headers, simulated jammed radio symbols and degraded
text images; see [Recovering garbled IP addresses](#recovering-garbled-ip-addresses).

This repository depends on [subbit](https://github.com/fitzyracing1/subbit)
and refers to [subbit-seeds](https://github.com/fitzyracing1/subbit-seeds)
for the sweep results. It does not change either project.

## Install

```bash
pip install git+https://github.com/fitzyracing1/nexus-ai-sub-nano
```

Or, from a checkout of this branch:

```bash
pip install -e ".[test]"
```

That also installs `subbit` from GitHub, and `numpy`.

## Predict

```python
import numpy as np
from nexus_ai_sub_nano import load, predict

model = load("0.53")          # or "0.28", "0.09", or a path to a .sbl1 file
X = np.random.rand(4, 784).astype(np.float32)   # pixels in [0, 1]
labels = model.predict(X)     # shape (4,)
probs = model.predict_proba(X)
print(model.bits_per_weight, model.file_bytes, model.stored_bytes)

# module-level helper
labels = predict(X, setting="0.28")
```

`predict` accepts a single flat image or a batch, and will divide by 255 if
the values look like 8-bit pixels.

## Evaluate on MNIST

```bash
nexus-ai-sub-nano list
nexus-ai-sub-nano eval                 # all three settings
nexus-ai-sub-nano eval --setting 0.53
python -m nexus_ai_sub_nano eval --setting 0.09
```

The eval command downloads MNIST (11 MB) to `$SUBBIT_DATA` (default
`~/.cache/subbit`) if needed, scores the 10,000-image test set, and prints
accuracy, on-disk file size, stored size in bytes, and bits per weight.

The previous `nexus-ai-nano` and `subbit-lite` commands are still installed
as deprecated aliases for `nexus-ai-sub-nano`.

## What is in a `.sbl1` file

Each file holds, for every weight matrix, the chosen per-block seed indices
(`seed_bits=12`), the quantized scales (`scale_bits=4`, one stage), the fp32
scale range, and the tensor header that subbit already counts. Biases are
IEEE fp16. Loading calls `subbit.decode` to regenerate the random candidates
from `PCG64([base_seed + layer_index, stage, block])` and multiply by the
stored scales.

The files in `nexus_ai_sub_nano/models/` were built with `scripts/build_models.py`
from the cached sweep MLP. Re-running that script needs the same cache (or it
will re-train the MLP for 3,000 steps) and writes new `.sbl1` files plus
`manifest.json`.

## Recovering garbled IP addresses

Three tiny seed-coded models read an IPv4 address that was corrupted or jammed in
your **own synthetic data**, for robustness and defense work:

| mode | what is corrupted | what the model returns |
|---|---|---|
| `header` | 20 IPv4 header bytes: random bit flips, a burst error, or erased bytes | source and destination IP |
| `radio` | the IP's bits sent as simulated BPSK or QPSK through AWGN plus a tone jammer or burst jammer | the IP |
| `image` | a rendered `192.168.001.001`-style text image with blur, noise and an occluding box | the IP string |

**Scope.** Everything is generated inside this repo: random synthetic headers,
simulated symbols, rendered pixels. There is no code to capture, sniff or
intercept traffic, and "jamming" only means adding simulated noise to synthetic
symbols. The results say nothing about real captures or real radio links.

```bash
nexus-ai-sub-nano ip --mode header          # or radio, image, all
nexus-ai-sub-nano ip --mode all -n 2000 --json out.json --markdown out.md
nexus-ai-sub-nano ip --mode radio --ip-dist uniform   # no address prior
nexus-ai-sub-nano ip --mode image --demo    # one corrupted example, step by step
```

Each cell in the tables below is **exact-IP % / per-octet %**. Exact-IP counts
every IP (a header has two) and needs all four octets right. Per-octet counts
single octets. Rows use fresh synthetic data (`n=2000`, seed 0, `--ip-dist mixed`).

### How the models are built

Each model is a **fixed front-end** (plain code, no stored weights) plus a
**seed-coded residual MLP** that learns a correction: `logits = front_end(x) + mlp(x)`.
The MLP's weights are stored the subbit way (a seed per block plus 4-bit scales,
12 seed bits, scales fine-tuned with seeds frozen). The codec `base_seed` (and
the block size) are chosen by a seed sweep on a held-out validation set, never
on the test rows. Weights are clipped during training so the scale grid is not
wasted on outliers.

| mode | fixed front-end |
|---|---|
| `header` | read the received source/destination bits; if exactly one byte is erased, fill it from the checksum syndrome |
| `radio` | blank values whose local energy is large (burst jamming), then soft-combine the 3 repeated copies of each bit |
| `image` | normalised correlation with the ten clean digit templates (scores); the read-out picks, per octet, the value 0..255 with the best digit log-probabilities |

I built it this way because a plain seed-coded MLP did not survive: the first
version fell from 72% (fp32) to about 1% exact-IP on validation once its weights
were rebuilt from seeds, even at 4 bits per weight. These tasks need near-exact
copying, and random-direction codes cannot do that from scales alone.

### Model sizes

| mode | architecture | weights | block | file bytes | stored bytes | bits / weight | val exact fp32 % | val exact seed-coded % | val exact front-end only % |
|---|---|---|---|---|---|---|---|---|---|
| header | 196-256-128-64 | 91,584 | 32 | 6,741 | 6,664 | 0.582 | 72.5 | 71.5 | 70.1 |
| radio | 97-192-96-32 | 40,448 | 32 | 3,296 | 3,220 | 0.637 | 59.6 | 58.1 | 57.4 |
| image | 72-192-96-10 | 33,514 | 8 | 9,048 | 8,972 | 2.142 | 60.0 | 54.4 | 48.0 |

"Stored bytes" is the exact subbit accounting (seeds, scales, headers, fp16
biases); the file adds a short container header. Validation scores are on a
mixed set of every corruption level, so they are lower than the easy rows below.
The `image` model needed block 8 (2.1 bits/weight): at block 32 (0.7 bits/weight)
its validation score (47%) fell below its own front-end (48%). Only `header` and
`radio` are under 1 bit per weight.

### Header results

Baselines: **raw read** takes the IP bytes as received. **Checksum baseline**
repairs one erased byte from the checksum, otherwise tries every single-bit flip
that makes the checksum valid and votes. It cannot repair bursts or several flips.

| condition | raw read | checksum baseline | front-end only | model |
|---|---|---|---|---|
| no corruption | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| bit flips, BER 0.1% | 97.3 / 99.3 | 97.4 / 99.3 | 97.3 / 99.3 | 97.4 / 99.4 |
| bit flips, BER 0.3% | 90.7 / 97.6 | 90.5 / 97.5 | 90.7 / 97.6 | 90.8 / 97.6 |
| bit flips, BER 1% | 73.6 / 92.5 | 73.4 / 92.4 | 73.6 / 92.5 | 73.6 / 92.5 |
| bit flips, BER 3% | 36.9 / 77.9 | 36.7 / 77.9 | 36.9 / 77.9 | 37.2 / 78.1 |
| burst, 4 bits | 78.5 / 93.1 | 78.2 / 93.0 | 78.5 / 93.1 | 78.2 / 93.1 |
| burst, 8 bits | 76.4 / 90.6 | 76.4 / 90.6 | 76.4 / 90.6 | 75.6 / 90.4 |
| burst, 16 bits | 72.1 / 85.9 | 72.1 / 85.9 | 72.1 / 85.9 | 71.1 / 85.4 |
| burst, 32 bits | 61.7 / 76.4 | 61.7 / 76.4 | 61.7 / 76.4 | 61.3 / 76.0 |
| 1 byte erased | 80.5 / 95.1 | 100.0 / 100.0 | 100.0 / 100.0 | 99.9 / 100.0 |
| 2 bytes erased | 64.9 / 90.4 | 64.9 / 90.4 | 64.9 / 90.4 | 68.0 / 91.3 |
| 3 bytes erased | 48.2 / 84.8 | 48.2 / 84.8 | 48.2 / 84.8 | 53.1 / 86.4 |
| 4 bytes erased | 38.1 / 80.2 | 38.1 / 80.2 | 38.1 / 80.2 | 43.4 / 82.3 |

### Radio results (BPSK)

SNR is per real dimension. The baseline is hard-decision demodulation plus a
majority vote over the 3 copies. "Front-end only" is the model with its learned
MLP removed. QPSK results (same trends) are in
[results/ip_results_mixed.md](results/ip_results_mixed.md).

| condition | hard-decision baseline | front-end only | model |
|---|---|---|---|
| AWGN 0 dB | 10.9 / 58.0 | 22.9 / 70.0 | 28.9 / 72.9 |
| AWGN 3 dB | 58.2 / 87.5 | 80.5 / 94.7 | 80.5 / 94.7 |
| AWGN 6 dB | 95.3 / 98.8 | 99.0 / 99.7 | 98.6 / 99.6 |
| AWGN 9 dB | 99.9 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 6 dB + tone jammer a=0.8 | 50.7 / 82.2 | 74.8 / 91.5 | 76.0 / 92.0 |
| 6 dB + tone jammer a=1.2 | 17.8 / 53.6 | 54.9 / 73.2 | 55.6 / 75.8 |
| 6 dB + tone jammer a=1.6 | 5.4 / 33.0 | 37.8 / 59.4 | 39.9 / 62.6 |
| 6 dB + burst 6% of frame | 85.3 / 96.1 | 79.1 / 94.4 | 78.7 / 94.3 |
| 6 dB + burst 12% of frame | 78.1 / 94.2 | 74.8 / 92.8 | 73.9 / 92.6 |
| 6 dB + burst 25% of frame | 66.6 / 90.4 | 65.4 / 89.7 | 64.9 / 89.5 |

### Image results

The baseline reads each digit by nearest-template matching and can return octets
above 255, which count as wrong. "Model, digit argmax" is the model's digit
choice per cell; "octet read-out" adds the 0..255 constraint.

| condition | template baseline | model, digit argmax | model, octet read-out |
|---|---|---|---|
| clean | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| blur 0.5, noise 0.10 | 100.0 / 100.0 | 99.8 / 100.0 | 100.0 / 100.0 |
| blur 0.8, noise 0.20 | 3.3 / 42.6 | 24.2 / 69.8 | 29.3 / 73.6 |
| blur 1.0, noise 0.30, occlusion | 0.0 / 4.7 | 0.1 / 15.1 | 0.2 / 18.6 |
| blur 1.2, noise 0.40, occlusion | 0.0 / 1.1 | 0.0 / 3.9 | 0.0 / 5.7 |

### What the numbers do and do not show

- **Most of the gain comes from the fixed front-ends, not from learning.** On
  uniform random IPs (`--ip-dist uniform`, no address prior;
  [results/ip_results_uniform.md](results/ip_results_uniform.md)) the learned
  MLPs add about nothing over their front-ends for `header` and `radio`, and are
  sometimes slightly worse (for example 16-bit header bursts, 71.7% vs 73.8% raw;
  radio at 3 dB BPSK, 75.0% vs 78.5% front-end only). The extra points the
  `header` model shows on 2 to 4 erased bytes in the mixed table come from
  address priors it learned (private ranges, destination near source); they
  vanish on uniform IPs.
- **Header:** the checksum can detect a flipped bit but not locate it, so flips
  and bursts in the IP fields are not recoverable beyond chance. Only a single
  erased byte is recovered (100% for the checksum baseline and the front-end,
  99.9% for the model).
- **Radio:** soft combining beats hard decisions by 20 to 35 points under AWGN
  and tone jamming. Under burst jamming the hard-decision baseline is ahead or
  level at every burst length in the mixed table (85% vs 79% at 6% of the frame,
  67% vs 65% at 25%, BPSK): the blanking front-end removed most of the damage
  that plain soft combining suffers, but it does not beat hard decisions here.
- **Image:** the model beats template matching where blur and noise are moderate
  (29% vs 3% exact at blur 0.8) and nothing recovers the heaviest rows; the
  digits are 5x7 pixels, so heavy blur plus occlusion leaves too little signal.
- The synthetic IP prior (`mixed`: half structured ranges) is shared by training
  and test data; baselines use no prior. Compare the uniform tables for the
  prior-free view.
- Small, synthetic, in-repo data only; one trained model per mode.

### Reproduce

```bash
python scripts/train_ip.py --mode all --seeds 8   # a few minutes on CPU; rewrites ip/models/*.sbl1
nexus-ai-sub-nano ip --mode all -n 2000 --json results/ip_results_mixed.json --markdown results/ip_results_mixed.md
```

## Tests

```bash
pytest -q
```

CI runs the packer tests, loads every shipped model, checks bits-per-weight
and file sizes, re-scores the MNIST test set when the dataset can be
downloaded, and runs small (n=200) evaluations of the three IP-recovery models
plus a training smoke test. The whole suite takes a few seconds.

MIT licensed. Copyright (c) 2026 Joshua Almeida.
