# cell-seg-unet

A small PyTorch project that finds cell nuclei in fluorescence microscopy images. A U-Net
labels every pixel as background, nucleus interior or nucleus boundary. A short
post-processing step turns these labels into separate nuclei.

Built in December 2026 with AI coding agents (Claude Code); the main design choices are explained in WALKTHROUGH.md.

## Sources

- Model: O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical
  Image Segmentation", 2015, [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).
- Data and evaluation: J. C. Caicedo et al., "Evaluation of Deep Learning Strategies for
  Nucleus Segmentation in Fluorescence Images", Cytometry Part A 95(9), 952-965, 2019,
  [doi:10.1002/cyto.a.23863](https://doi.org/10.1002/cyto.a.23863), with its
  [code](https://github.com/carpenterlab/unet4nuclei).

## Results

Results: not measured yet

## Compared with the U-Net paper

The same:

- An encoder and a decoder with two 3x3 convolutions and ReLU per level
- 2x2 max pooling on the way down, with twice as many channels per level
- 2x2 transposed convolutions on the way up
- Skip connections that concatenate encoder features with decoder features
- A final 1x1 convolution that gives one score per class

Different:

- Convolutions are padded, so the output has the size of the input. The paper uses unpadded
  convolutions and gets a smaller output.
- Prediction runs on the whole image, which is mirrored at the edge only to reach a divisible
  size. The paper predicts large images in overlapping tiles with mirrored context.
- Batch norm follows every 3x3 convolution. The paper has no batch norm.
- There is no dropout. The paper uses it at the end of the encoder.
- The loss is unweighted cross-entropy plus Dice loss. The paper uses cross-entropy with a
  weight map that balances the classes and is high between touching cells.
- There are three classes, with an own class for the boundary. The paper separates touching
  cells with the weight map.
- Augmentation is random crops and flips. The paper uses shifts, rotations, changes of the
  grey values and elastic deformation.
- The crop size and the batch size are free. The paper trains on tiles of 572 x 572 pixels,
  one per step.
- The optimiser is Adam. The paper uses stochastic gradient descent with high momentum.
- Weights start from the PyTorch default initialisation. The paper uses He initialisation.
- The number of channels and levels is free. The paper starts with 64 channels and halves
  the image 4 times.

## Compared with the evaluation of Caicedo et al.

The same: the official image lists, objects matched by intersection over union (IoU), F1 at
the IoU thresholds 0.50, 0.55, ..., 0.95, and annotations below 25 pixels removed (the limit
in the preprocessing settings of the reference code).

Different:

- The reference code computes F1 per image. This project adds up the counts of all images
  and computes one F1, so every nucleus has the same weight.
- The boundary in the target is one pixel wide and lies inside the nucleus. The reference
  configuration uses a boundary of two pixels.
- The post-processing is different, so scores are not directly comparable with the paper.

## Data

[BBBC039](https://bbbc.broadinstitute.org/BBBC039), version 1: 200 fields of view of U2OS
cells with the Hoechst DNA stain. Each image is a 16-bit TIFF file with 520 x 696 pixels.
Each mask is a PNG file in which touching nuclei have different colours. The data set has
official lists with 100 training, 50 validation and 50 test images. This project uses them
with `--split official`. The seed then controls only the initial weights, the image order,
the augmentation and the choice of images when `--max-train-images` is a number.

Citation requested by the collection:

> We used image set BBBC039v1 Caicedo et al. 2018, available from the Broad Bioimage
> Benchmark Collection [Ljosa et al., Nature Methods, 2012].

Licence line of the collection:

> Copyright: CC0. To the extent possible under law, the various contributors of the
> imagesets have waived all copyright and related or neighboring rights to BBBC039v1.

## Setup

Python 3.13 is needed. The project was tested on macOS with an Apple chip.
`requirements.txt` also lists the Linux and Windows packages, but these were not tested.

```sh
python3.13 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements.txt
.venv/bin/pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pytest -q
.venv/bin/python -m cellseg.download_data
```

The last command downloads three archives (81 MB) into `data/` and compares them with the
SHA-256 values in the script. It unpacks an archive only if the value is correct.
`setuptools` is in the requirements because the third command builds the package with it.

## Train

Every count, the learning rate and the seed must be given. There are no defaults, so each
run is a deliberate choice. Replace each word in capital letters:

```sh
.venv/bin/python -m cellseg.train \
    --epochs EPOCHS --batch-size BATCH --crop-size PIXELS \
    --learning-rate RATE --seed SEED --max-train-images COUNT_OR_all \
    --base-width 32 --depth 4 --split official --run-dir runs/NAME
```

- One epoch takes one random crop from each training image. With all 100 images, an epoch is
  only 100 crops, so useful epoch numbers are higher than for larger data sets.
- `--base-width 32 --depth 4` gives a model with 7,762,531 parameters. This is half the
  width of the U-Net paper.
- The crop size must be divisible by 2 to the power of the depth, and at most 520.
- The run folder gets `log.json` (settings and metrics of every epoch) and `best.pt` (the
  epoch with the best mean object F1 on the validation images).

## Evaluate

```sh
.venv/bin/python -m cellseg.evaluate \
    --checkpoint runs/NAME/best.pt --out-dir runs/NAME/test --panels COUNT
```

This writes `metrics.json` for the test images. It also draws the first COUNT test images in
list order, each with image, ground truth and prediction.

## Files

| File | Content |
|---|---|
| `src/cellseg/download_data.py` | download, hash check, unpacking |
| `src/cellseg/data.py` | loading, mask conversion, split, augmentation |
| `src/cellseg/model.py` | the U-Net |
| `src/cellseg/losses.py` | cross-entropy and Dice loss |
| `src/cellseg/metrics.py` | pixel Dice and IoU, object F1 |
| `src/cellseg/train.py` | training loop and command line |
| `src/cellseg/evaluate.py` | test metrics and image panels |

## Licence

The code has the MIT licence, see `LICENSE`. The data set is not part of this repository.
