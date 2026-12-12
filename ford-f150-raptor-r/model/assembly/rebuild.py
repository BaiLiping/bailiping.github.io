"""Reproduce the assembled panel treatment on the Ford Raptor R GLB."""
from argparse import ArgumentParser
from pathlib import Path
import sys

# Keep one copy of the measured body sections and their interpolation rules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exterior"))
from fitting import Model
import front
import wells
import cab


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="The shipped truck or the original base GLB")
    parser.add_argument("output", type=Path, help="A separate output GLB")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Choose separate input and output filenames.")
    model = Model(args.source)
    front.apply(model)
    wells.apply(model)
    cab.apply(model)
    model.save(args.output)


if __name__ == "__main__":
    main()
