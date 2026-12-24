"""Launch the paired native LeJEPA study with this checkout's loss registry."""

from argparse import ArgumentParser
from pathlib import Path


def main() -> None:
    from lenepa_pilot.p0.train import launch

    p = ArgumentParser(description=__doc__)
    for key in ("train", "tasks", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=("baseline", "random-final", "profile", "train"),
        required=True,
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--only", default="")
    launch(Path(__file__).with_suffix(".json"), **vars(p.parse_args()))


if __name__ == "__main__":
    main()
