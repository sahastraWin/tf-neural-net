<div align="center">

# tf-neural-net

**A neural network built from its equations, and a map of how it learns.**

Layers, losses, optimizers and the training loop are written on plain TensorFlow operations.
No Keras layers, no `model.fit()`, no scikit-learn.

[![CI](https://github.com/sahastraWin/tf-neural-net/actions/workflows/ci.yml/badge.svg)](https://github.com/sahastraWin/tf-neural-net/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18+-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-b3125e)](LICENSE)

**[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Design decisions](#design-decisions) · [Limits](#limits)**

<img src="docs/trail.gif" alt="A dot walks down a contour map of the loss, one step per epoch, and returns to the flag at the best epoch" width="820">

<sub>A real training run. Each dot is one epoch, the contour lines are the validation loss around
the path, and the flag marks the epoch that was kept.</sub>

</div>

## At a glance

| | |
| --- | --- |
| **99.12%** on MNIST | Mean of three seeds, ± 0.03, with 235,146 parameters and no convolutions |
| **About 1e-7** gradient difference | Backpropagation derived by hand agrees with `tf.GradientTape` |
| **4.9 times faster** | 38,000 images per second with a compiled step, 7,900 without, on a CPU |
| **98 Python tests** | 98% coverage, with type checks and linting in CI |

## The app

<table>
<tr>
<td width="50%"><img src="docs/runs-dark.png" alt="The Runs page in the dark theme, with the map, the curves and the test accuracy"><br><b>Runs.</b> Replay the training on the map. See the curves, the confusion matrix, the worst mistakes and every layer.</td>
<td width="50%"><img src="docs/draw.png" alt="The Draw page, where a hand-drawn 3 is read as a 3"><br><b>Draw.</b> Draw a digit or upload a picture. See the answer, the pixels that led to it and the units that responded.</td>
</tr>
<tr>
<td><img src="docs/compare.png" alt="The Compare page, with test and training accuracy of all runs"><br><b>Compare.</b> Test and training accuracy of every run, and the gap between them.</td>
<td><img src="docs/train.png" alt="The Train page, with presets and settings"><br><b>Train.</b> Choose layers and settings, watch the loss live, and stop at any time.</td>
</tr>
</table>

## Quick start

You need **Python 3.11 or 3.12** and **Node 22.13 or newer**. No API key and no GPU.

```sh
git clone https://github.com/sahastraWin/tf-neural-net.git
cd tf-neural-net
python -m venv .venv
.venv\Scripts\activate            # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py serve              # API on http://localhost:8040
```

In a second terminal:

```sh
npm --prefix web install
npm --prefix web run dev          # app on http://localhost:3040
```

Or with Docker: `docker compose up --build`, then open http://localhost:3040.

Eight trained networks are included, so there is something to explore at once. The datasets
(about 11 MB and 30 MB) are downloaded the first time you train.

<details>
<summary><b>Command line</b></summary>

<br>

| Command                                                    |                                                |
| ---------------------------------------------------------- | ---------------------------------------------- |
| `python main.py train --config experiments/configs/baseline.yaml` | Train in the terminal                   |
| `python main.py compare`                                   | All runs in a table                            |
| `python main.py evaluate`                                  | Test the newest run again from its saved weights |
| `python main.py predict digit.png`                         | Read one picture                               |
| `python main.py tune --n-samples 10`                       | Search for better settings                     |
| `python main.py plots`                                     | Six plots of a run as PNG files                |
| `python main.py gradcheck`                                 | Compare the gradients with hand-derived ones   |
| `python main.py benchmark`                                 | Measure everything under [Results](#results)   |

Add `--help` to any of them for the options.

</details>

## How it works

```mermaid
flowchart LR
    A["Images<br/>54k train, 6k validation, 10k test"] --> B["Shuffle, shift, batch"]
    subgraph step ["One step, compiled with tf.function"]
        direction LR
        C["Forward<br/>dense, ReLU, dropout"] --> D["Loss + L2"]
        D --> E["Gradients"]
        E --> F["Clip"]
        F --> G["Adam or SGD"]
        G --> C
    end
    B --> C
    G -->|after each epoch| H["Score on validation images"]
    H --> I["Early stopping<br/>keeps the best weights"]
    I --> J["Test images, once"]
    J --> K["Map, mistakes, layers"]
```

**Forward.** A dense layer computes `xW + b`, and an activation bends the result. Without the
bend, any stack of layers would equal a single one.

**Backward.** The chain rule, applied from the loss to the input, says how the loss changes
with each weight. `tf.GradientTape` records every operation of the forward pass and replays
the record in reverse. [backprop.py](src/nn/backprop.py) does the same without the tape, from
formulas. `gradcheck` compares the two: the largest difference is about 1e-7, which is
rounding.

**Update.** Each weight takes a small step against its gradient.

### Reading the map

A network with 235,146 parameters moves through a space that cannot be drawn. The map is a flat
cut through it, along the two directions in which training moved most: the first two principal
components of the path. The loss is then computed on 2,000 validation images at 25 × 25 points.
Each run says how much of its movement the two directions hold. What lies outside this plane is
not visible.

### Where things are

| Folder                                             |                                                        |
| -------------------------------------------------- | ------------------------------------------------------ |
| [src/nn/layers](src/nn/layers)                     | Dense, dropout, ReLU, leaky ReLU, sigmoid, tanh, softmax |
| [src/nn/losses.py](src/nn/losses.py)               | Categorical and binary cross-entropy, squared error, L2 |
| [src/nn/optimizers.py](src/nn/optimizers.py)       | Adam, and SGD with momentum                            |
| [src/nn/trainer.py](src/nn/trainer.py)             | The loop: tape, clipping, schedules, early stopping    |
| [src/nn/backprop.py](src/nn/backprop.py)           | The same gradients by hand, to check the tape          |
| [src/nn/landscape.py](src/nn/landscape.py)         | The map                                                |
| [experiments](experiments)                         | Configs, saved runs, and the search for settings       |
| [src/api/app.py](src/api/app.py), [web](web)       | The API (FastAPI) and the web app (Next.js)            |

## Design decisions

**The loss is computed from scores, not from probabilities.** The common
`log(clip(softmax(z), 1e-7, 1))` avoids `log(0)`, but clipping has a gradient of zero. An
example that is confidently wrong then teaches nothing, and that is the one that should
teach most. `log_softmax` subtracts the largest score first, so it needs no epsilon.

**He initialization for ReLU.** ReLU sets about half of its inputs to zero, which halves the
signal in every layer. A variance of `2 / inputs` makes up for it. Glorot assumes an
activation that passes everything, so in a test with 20 ReLU layers its signal shrinks to
less than a thousandth. The values come from a truncated normal distribution, whose spread
is only 88% of the number you ask for, so the code divides by that.

**Inverted dropout.** Units that stay are scaled up by `1 / (1 - rate)` during training, so
nothing has to change when the network is used.

**Adam corrects its means.** Both running means start at zero. Without the correction, the
first step would be about three times too long.

**Clipping shortens the whole gradient.** Cutting each number on its own would also change
its direction.

**L2 on weights, not on biases.** A bias moves a layer up or down and does not make it more
complicated.

**Cosine or constant rate.** The cosine schedule falls smoothly to 1% of the start. Halving
every ten epochs is there too, but its jumps come at times that have nothing to do with the
training.

**Training accuracy is measured like validation accuracy.** Both come from the same weights
after the epoch, without dropout and without the penalty. The loss seen during training is a
different quantity, and comparing it would make the gap look smaller than it is.

**The test images are used once.** Early stopping and the search for settings look only at
the validation images. The search tests just its winner.

**Batches are prepared ahead.** `prefetch` fills the next batch while the current one trains.

## Results

Each config was trained three times with different seeds. The table shows the mean and the
standard deviation on the 10,000 test images. The gap is training minus test accuracy.

**MNIST, digits**

| Config | What is different | Parameters | Test accuracy | Gap (points) | Best epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | Nothing against overfitting | 235,146 | 97.62% ± 0.13 | 1.42 ± 0.16 | 4 |
| deep_wide | Two more layers | 575,050 | 97.96% ± 0.16 | 1.58 ± 0.17 | 6 |
| regularized | Dropout 0.3 and L2 0.001 | 235,146 | 97.81% ± 0.18 | 0.62 ± 0.11 | 20 |
| augmented | Images shifted by up to 2 pixels, dropout 0.1, cosine rate | 235,146 | 99.12% ± 0.03 | 0.42 ± 0.02 | 46 |

**Fashion-MNIST, clothes**

| Config | What is different | Parameters | Test accuracy | Gap (points) | Best epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | Nothing against overfitting | 235,146 | 88.62% ± 0.70 | 4.22 ± 0.86 | 12 |
| deep_wide | Two more layers | 575,050 | 88.60% ± 0.27 | 3.58 ± 0.33 | 9 |
| regularized | Dropout 0.3 and L2 0.001 | 235,146 | 86.75% ± 0.26 | 2.09 ± 0.16 | 19 |
| augmented | Images shifted by up to 2 pixels, dropout 0.1, cosine rate | 235,146 | 88.73% ± 0.11 | 1.63 ± 0.03 | 50 |

**A smaller gap is not the goal by itself.** Dropout and L2 cut the gap by more than half on
both datasets. On digits the test accuracy stays about the same. On clothes it falls by
almost two points: the network also got worse on the images it learned from.

**Shifting the images helps where it fits.** On digits it takes the test errors from 2.4% to
0.9%. On clothes, which are all centred and fill the image, the test accuracy does not
change by more than chance.

**More parameters did little.** Two more layers gain 0.3 points on digits and nothing on
clothes.

Baseline and regularized on clothes, seed 0. Without regularization the validation loss
rises again while the training loss keeps falling:

![Curves of the baseline on Fashion-MNIST](docs/fashion-baseline-curves.png)
![Curves of the regularized config on Fashion-MNIST](docs/fashion-regularized-curves.png)

**Speed.** Compiled with `tf.function`, one step handles 38,000 images per second, and 7,900
without it (batches of 64, 24 CPU threads, no GPU). A run takes between half a minute and
two minutes.

**Search.** `tune --n-samples 12` tried 12 of 108 settings with 8 epochs each. The best one
by validation accuracy (layers 512 and 256, rate 0.003, no dropout) gets 98.48% of the
digits. That is better than the first three configs and worse than shifting the images.

`python main.py benchmark` repeats the table and writes
[benchmarks/results.json](benchmarks/results.json). It takes about
half an hour. The runs with seed 0 become the networks that come with the project.

## Limits

- The network always answers with one of ten classes. It has no way to say that a picture is
  something else, and a high certainty does not mean that it is right.
- A dense network does not know that neighbouring pixels belong together. A convolutional
  network does better on both datasets, mostly on clothes.
- A drawing is centred and scaled like the MNIST images before it is read. For clothes, a
  sketch is a poor match for the photos it learned from. Upload a photo instead.
- Pixel influence is the gradient times the pixel. It explains the score near this one
  picture and is not a full account of the decision.
- The API has no login and trains one network at a time. It listens on localhost only.

## Tests

```sh
pip install -r requirements-dev.txt
python -m pytest
npm --prefix web test
```

98 tests for Python (98% coverage) and 6 for the web app. They need no download: the images are
ten made-up patterns with noise. GitHub Actions runs them with type checks and linting on
Python 3.11 and 3.12.

## Next

- A convolution layer with its own gradient check.
- Temperature scaling, so that "90% sure" is right nine times out of ten.

## License

[MIT](LICENSE)
