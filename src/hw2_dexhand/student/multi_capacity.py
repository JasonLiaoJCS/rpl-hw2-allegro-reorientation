"""Compare two actor sizes on the same fixed multi-object DAgger data."""
import argparse
from pathlib import Path
import shutil
from types import SimpleNamespace

from omegaconf import OmegaConf
import torch

from hw2_dexhand.student.distill import atomic_save, fit, sha256


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    source = Path(args.student_config)
    source_hash = sha256(source)
    for seed, path in enumerate(args.dataset, 1):
        data = torch.load(path, map_location="cpu", weights_only=True)
        metadata = data["metadata"]
        if metadata["cell"] != "multi/so3_absolute" or metadata["student_config_sha256"] != source_hash:
            raise ValueError("Dataset must match the original multi SO(3) student config")
        if data["observations"].shape != (786432, 109):
            raise ValueError("Expected the 4x projected three-expert dataset")
        dataset_hash = sha256(path)
        for width in ("base", "wide"):
            folder = output / f"{width}_s{seed}"
            folder.mkdir()
            config = folder / "overlay.yaml"
            if width == "base":
                shutil.copyfile(source, config)
            else:
                larger = OmegaConf.load(source)
                larger.algo.actor.hidden_dims = [1024, 512, 256]
                OmegaConf.save(larger, config)
            prepared = folder / "data.pt"
            atomic_save(data | {"metadata": metadata | {"source_dataset_sha256": dataset_hash,
                        "student_config_sha256": sha256(config)}}, prepared)
            print(f"Fitting {width} on dataset seed {seed}", flush=True)
            fit(SimpleNamespace(**vars(args) | {
                "seed": seed, "dataset": str(prepared), "student_config": str(config), "output": str(folder),
                "mode": "bc", "teacher": None, "teacher_config": None, "initial": None,
                "resume": None, "action_target": "raw",
            }))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--student-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.learning_rate) <= 0:
        parser.error("Training settings must be positive")
    run(args)


if __name__ == "__main__":
    main()
