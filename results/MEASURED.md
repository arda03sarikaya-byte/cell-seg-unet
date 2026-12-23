# Measured results

Date: 2026-12-23 (UTC). Commit of the code: 2729127 (`main`).

Status: both approved runs passed. Run 1 (2 epochs, timing) and run 2 (150 epochs) ran on
the same machine. The best checkpoint of run 2 was evaluated once on the 50 test images.
All numbers come from one run with seed 0; no repeat with another seed was made.

## Machine

- Cloud container (KVM), Linux 6.18.44
- CPU: Intel(R) Xeon(R) Processor @ 2.80GHz, 4 cores (1 thread per core)
- RAM: 16473148 kB (about 15.7 GiB)
- GPU: none (`torch.cuda.is_available()` is False; device chosen automatically: cpu)
- Python 3.13.18, torch 2.15.0+cu132, 4 torch threads

## Set-up

- `python3.13 -m venv .venv`: passed
- `.venv/bin/pip install --require-hashes -r requirements.txt`: passed
- `.venv/bin/pip install --no-build-isolation --no-deps -e .`: passed
- `.venv/bin/python -m pytest -q`: 48 passed in 12.25s

## Data

- The download host `data.broadinstitute.org` is blocked by the network policy of the
  container (`403 Forbidden (agent proxy: no rule or network setting allows this host)`).
- The three archives were instead taken from branch `data-archives-temp` of this repository
  (`archives/images.zip`, `archives/masks.zip`, `archives/metadata.zip`), as instructed by the
  session that acts for the owner, and placed in `data/archives/`.
- `.venv/bin/python -m cellseg.download_data` then made no network request, checked the pinned
  SHA-256 values and unpacked. Printed hashes:
  - images.zip  sha256 6f30a5d4fe38c928ded972704f085975f8dc0d65d9aa366df00e5a9d449fddd7
  - masks.zip  sha256 f9e6043d8ca56344a4886f96a700d804d6ee982f31e2b2cd3194af2a053c2710
  - metadata.zip  sha256 a2c1f900bed9ba92a99553efd4c2ae98598433691c7401d818653ab61110deb2
  - "All archives match the pinned hashes."

## Run 1 (timing, 2 epochs): passed

Command:

```sh
.venv/bin/python -m cellseg.train --epochs 2 --batch-size 8 --crop-size 256 --learning-rate 0.001 --seed 0 --max-train-images all --base-width 32 --depth 4 --split official --run-dir runs/run1-2epochs
```

Measurement tool: `/usr/bin/time` is not installed in the container and no package was added.
Wall-clock time and peak memory were measured with a small Python wrapper around the same
command (`time.monotonic()` and `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss`, the same
kernel counter that `/usr/bin/time -v` reports as "Maximum resident set size").

- Total wall-clock time: 245.6 s (whole process: imports, loading 150 images, 2 epochs, each
  with validation on 50 images, checkpoint writes)
- Time per epoch, total / 2: 122.8 s (includes the start-up cost)
- Time of epoch 2 alone, from file timestamps (`best.pt` written at the end of epoch 1,
  `log.json` written at the end of epoch 2): 97.4 s (training plus validation)
- Peak memory (peak resident set size): 3648704 kB (about 3.48 GiB)
- CPU time: 701.6 s user, 51.7 s system
- Final training loss (epoch 2): 1.0624395036697387

Console output, copied exactly:

```
epoch 1/2  training loss 1.4060  validation loss 1.6831  validation object F1 0.3052
epoch 2/2  training loss 1.0624  validation loss 1.3481  validation object F1 0.0777
```

Validation metrics per epoch (50 validation images), from `results/run1-2epochs/log.json`:

| Metric | Epoch 1 | Epoch 2 |
|---|---|---|
| training_loss | 1.4059944200515746 | 1.0624395036697387 |
| validation loss | 1.6831160736083985 | 1.3481275463104248 |
| pixel_dice | 0.8035467644807737 | 0.6865663588618749 |
| pixel_iou | 0.6716073312569192 | 0.5227263390839807 |
| object_f1 0.50 | 0.6140572390572391 | 0.3197775460549183 |
| object_f1 0.55 | 0.5993265993265994 | 0.2062333449194763 |
| object_f1 0.60 | 0.5780723905723906 | 0.1121538639786815 |
| object_f1 0.65 | 0.5290404040404041 | 0.058625883443401694 |
| object_f1 0.70 | 0.38741582491582494 | 0.03684393465415363 |
| object_f1 0.75 | 0.19675925925925927 | 0.023635731664928744 |
| object_f1 0.80 | 0.08312289562289563 | 0.013903371567605145 |
| object_f1 0.85 | 0.04061447811447812 | 0.005097902908121886 |
| object_f1 0.90 | 0.01893939393939394 | 0.0011586142973004287 |
| object_f1 0.95 | 0.005050505050505051 | 0.0 |
| object_f1_mean | 0.30523989898989906 | 0.07774301934885876 |

## Gate

Rule of the brief: estimate of run 2 = (seconds per epoch of run 1) x 150; stop if above
60 minutes.

- With 122.8 s per epoch (total / 2): 18420 s = 307 minutes. This was an estimate.
- With 97.4 s per epoch (epoch 2 alone): 14610 s = 243.5 minutes. This was an estimate.

Both were above 60 minutes, so run 2 was first not started. The owner then lifted the gate
on 2026-12-23 ("Cloud, 5 hours", relayed by the session that acts for the owner), and run 2
was started on the same machine. Measured time of run 2: 11730.0 s = 195.5 minutes.

## Run 2 (150 epochs): passed

Command (same numbers as run 1, only `--epochs` and `--run-dir` differ):

```sh
.venv/bin/python -u -m cellseg.train --epochs 150 --batch-size 8 --crop-size 256 --learning-rate 0.001 --seed 0 --max-train-images all --base-width 32 --depth 4 --split official --run-dir runs/run2-150epochs
```

`-u` is the Python switch for unbuffered output, so that the log file shows each epoch at
once; it does not change the run. The process ran detached under the same wrapper as run 1.

- Start: 2026-12-23T18:07:29Z. End: about 21:23 UTC. Exit code 0.
- Total wall-clock time: 11730.0 s (195.5 minutes; whole process, each epoch with validation
  on 50 images)
- Time per epoch, total / 150: 78.2 s
- Peak memory (peak resident set size): 3813236 kB (about 3.64 GiB)
- CPU time: 40728.1 s user, 3267.3 s system
- Final training loss (epoch 150): 0.21262392342090608
- Best epoch by mean object F1 on the validation images: 144 (this is `best.pt`)

Last console lines, copied exactly:

```
epoch 149/150  training loss 0.2185  validation loss 0.2382  validation object F1 0.8065
epoch 150/150  training loss 0.2126  validation loss 0.2424  validation object F1 0.8030
```

The time per epoch was not constant over the run (about 90 s in the first epochs, about 60 to
80 s later, read from the log at 9-minute checks); the cause was not measured.

## Evaluation

### Test list (50 images), checkpoint of epoch 144

Command:

```sh
.venv/bin/python -m cellseg.evaluate --checkpoint runs/run2-150epochs/best.pt --out-dir runs/run2-150epochs/test --panels 3
```

Output, copied exactly:

```
{
  "loss": 0.2182786777615547,
  "pixel_dice": 0.9700912085201807,
  "pixel_iou": 0.9419195335989995,
  "object_f1": {
    "0.50": 0.9230332829046899,
    "0.55": 0.9056354009077155,
    "0.60": 0.899016641452345,
    "0.65": 0.892965204236006,
    "0.70": 0.8886157337367625,
    "0.75": 0.8797276853252648,
    "0.80": 0.8678139183055976,
    "0.85": 0.8366111951588502,
    "0.90": 0.7528366111951589,
    "0.95": 0.48732980332829046
  },
  "object_f1_mean": 0.8333585476550681
}
```

### Validation list (50 images), from `log.json` of run 2

`cellseg.evaluate` evaluates only the test list; it has no option for the validation list.
The validation numbers are the ones the training loop wrote per epoch. The checkpoint was
chosen on these images, so the column of epoch 144 is a selected maximum.

| Metric | Epoch 144 (best, `best.pt`) | Epoch 150 (last) |
|---|---|---|
| training_loss | 0.22480550408363342 | 0.21262392342090608 |
| validation loss | 0.24131619185209274 | 0.24238472551107407 |
| pixel_dice | 0.9647738407935968 | 0.965401080479171 |
| pixel_iou | 0.931944997925077 | 0.9331162658919973 |
| object_f1 0.50 | 0.9247746919256943 | 0.9017674418604651 |
| object_f1 0.55 | 0.9058304211881553 | 0.878139534883721 |
| object_f1 0.60 | 0.8938752988780577 | 0.866046511627907 |
| object_f1 0.65 | 0.8878057752437005 | 0.8587906976744186 |
| object_f1 0.70 | 0.8806327018576421 | 0.851906976744186 |
| object_f1 0.75 | 0.8710686040095641 | 0.8429767441860465 |
| object_f1 0.80 | 0.855251057568512 | 0.8312558139534884 |
| object_f1 0.85 | 0.8195696155968365 | 0.8052093023255814 |
| object_f1 0.90 | 0.7255839617436086 | 0.7227906976744186 |
| object_f1 0.95 | 0.4622034210042303 | 0.47125581395348837 |
| object_f1_mean | 0.8226595549016003 | 0.803013953488372 |

The mean object F1 on the validation images moved between about 0.78 and 0.82 from epoch to
epoch in the last epochs (see `log.json`). Spread over seeds: not measured.

## Files

- `results/run1-2epochs/log.json`: configuration and metrics per epoch of run 1
- `results/run1-2epochs/console.txt`: console output of run 1 with the line of the wrapper
- `results/run2-150epochs/log.json`: configuration and metrics per epoch of run 2
- `results/run2-150epochs/console.txt`: console output of run 2 with the line of the wrapper
- `results/run2-150epochs/test/metrics.json`: test metrics as written by `cellseg.evaluate`
- `results/run2-150epochs/test/console.txt`: printed output of `cellseg.evaluate`
- `results/run2-150epochs/test/*.png`: the first 3 test images in list order (image, ground
  truth, prediction)

No checkpoint and no data file is in this folder.
