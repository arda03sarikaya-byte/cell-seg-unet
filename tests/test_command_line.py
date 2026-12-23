import json

import numpy as np
import pytest
import tifffile
from PIL import Image

from cellseg import evaluate, train

ARGUMENTS = {
    "--epochs": "1",
    "--batch-size": "2",
    "--crop-size": "32",
    "--learning-rate": "0.01",
    "--seed": "0",
    "--max-train-images": "2",
    "--base-width": "2",
    "--depth": "2",
    "--split": "official",
    "--run-dir": "unused",
}


def as_list(arguments: dict[str, str]) -> list[str]:
    return [text for pair in arguments.items() for text in pair]


@pytest.mark.parametrize("missing", ARGUMENTS)
def test_parser_refuses_a_call_with_a_missing_argument(missing, capsys):
    arguments = {key: value for key, value in ARGUMENTS.items() if key != missing}
    with pytest.raises(SystemExit) as error:
        train.parse_args(as_list(arguments))
    assert error.value.code != 0
    assert f"the following arguments are required: {missing}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("--epochs", "0"),
        ("--max-train-images", "some"),
        ("--learning-rate", "-1"),
        ("--crop-size", "30"),
    ],
)
def test_parser_refuses_invalid_values(name, value):
    with pytest.raises(SystemExit):
        train.parse_args(as_list(ARGUMENTS | {name: value}))


def test_parser_accepts_all_images():
    args = train.parse_args(as_list(ARGUMENTS | {"--max-train-images": "all"}))
    assert args.max_train_images == "all"


@pytest.mark.parametrize("missing", ["--checkpoint", "--out-dir", "--panels"])
def test_evaluation_parser_refuses_a_call_with_a_missing_argument(missing, capsys):
    arguments = {"--checkpoint": "a", "--out-dir": "b", "--panels": "1"}
    del arguments[missing]
    with pytest.raises(SystemExit) as error:
        evaluate.parse_args(as_list(arguments))
    assert error.value.code != 0
    assert f"the following arguments are required: {missing}" in capsys.readouterr().err


def write_synthetic_data_set(folder) -> None:
    """Eight 40 x 52 images with one bright square each, in the layout of BBBC039."""
    for name in ("images", "masks", "metadata"):
        (folder / name).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for number in range(8):
        mask = np.zeros((40, 52, 4), dtype=np.uint8)
        top, left = rng.integers(0, 25, size=2)
        mask[top : top + 12, left : left + 12, 0] = 1
        image = 100 + 900 * mask[..., 0].astype(np.uint16) + rng.integers(0, 50, (40, 52))
        tifffile.imwrite(folder / "images" / f"{number}.tif", image.astype(np.uint16))
        Image.fromarray(mask).save(folder / "masks" / f"{number}.png")
    for subset, numbers in {"training": "0123", "validation": "45", "test": "67"}.items():
        lines = "".join(f"{number}.png\n" for number in numbers)
        (folder / "metadata" / f"{subset}.txt").write_text(lines)


def test_train_and_evaluate_on_a_synthetic_data_set(tmp_path):
    data_dir, run_dir, out_dir = tmp_path / "data", tmp_path / "run", tmp_path / "out"
    write_synthetic_data_set(data_dir)
    common = ["--data-dir", str(data_dir), "--device", "cpu"]
    train.main(as_list(ARGUMENTS | {"--run-dir": str(run_dir)}) + common)

    log = json.loads((run_dir / "log.json").read_text())
    assert len(log["epochs"]) == 1
    assert len(log["training_images"]) == 2

    checkpoint = ["--checkpoint", str(run_dir / "best.pt")]
    evaluate.main(checkpoint + ["--out-dir", str(out_dir), "--panels", "1"] + common)
    report = json.loads((out_dir / "metrics.json").read_text())
    assert report["test_images"] == 2
    assert 0 <= report["metrics"]["object_f1_mean"] <= 1
    assert [path.name for path in out_dir.glob("*.png")] == ["6.png"]
