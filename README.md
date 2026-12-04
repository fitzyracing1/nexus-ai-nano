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

## Tests

```bash
pytest -q
```

CI runs the packer tests, loads every shipped model, checks bits-per-weight
and file sizes, and re-scores the MNIST test set when the dataset can be
downloaded.

MIT licensed. Copyright (c) 2026 Joshua Almeida.
