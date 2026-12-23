# Measured results

Date: 2026-12-23 (UTC). Commit of the code: 2729127 (`main`).

Status: run 1 (timing) passed. The time gate failed, so run 2 (150 epochs) was NOT started.
There is no trained model and no test metric. The numbers of run 1 below come from a 2-epoch
timing run and say nothing about the quality the model can reach.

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

## Gate: failed

Rule: estimate of run 2 = (seconds per epoch of run 1) x 150; stop if above 60 minutes.

- With 122.8 s per epoch (total / 2): 18420 s = 307 minutes. This is an estimate, not a result.
- With 97.4 s per epoch (epoch 2 alone): 14610 s = 243.5 minutes. This is an estimate, not a result.

Both are above 60 minutes. Run 2 was not started.

## Run 2 (150 epochs)

Not run. Time per epoch, total time, peak memory, final training loss: not measured.

## Evaluation

Not run (there is no checkpoint of run 2). Test metrics: not measured. Validation metrics of
run 2: not measured. Example pictures: none.

Note for a later run: `cellseg.evaluate` evaluates only the test list; it has no option for
the validation list. Validation metrics are available per epoch in `log.json` of a run.

## Files

- `results/run1-2epochs/log.json`: configuration and metrics per epoch of run 1
- `results/run1-2epochs/console.txt`: console output of run 1 with the line of the wrapper
