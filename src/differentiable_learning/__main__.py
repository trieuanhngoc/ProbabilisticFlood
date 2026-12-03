"""Command-line calibration through a separately installed solver adapter."""
import argparse
import importlib
import json
from pathlib import Path
from .lbfgsb import calibrate
from .parameters import ParameterSpace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, help="External adapter as module:factory")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event", required=True, choices=["E023", "E033"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.input.is_dir() or not any(args.input.iterdir()):
        parser.error("Input is empty. Supply your authorized mesh, forcings, boundaries, and observations.")
    module, separator, name = args.backend.partition(":")
    if not separator or not module or not name:
        parser.error("Use --backend module:factory for a separately installed solver adapter.")
    try:
        factory = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        parser.error(f"Cannot load the external solver adapter {args.backend!r}: {exc}. "
                     "The SWE solver and its adapter are not included in this package. See src/differentiable_learning/README.md.")
    config = json.loads(args.config.read_text())
    config["event"] = args.event
    parameters = config["parameters"]
    space = ParameterSpace(tuple(parameters["lower"]), tuple(parameters["upper"]), tuple(parameters["initial"]))
    # Factory returns the objective callback plus a stable hash of its sources,
    # settings, runtime and input files. The callback owns all hydraulic work.
    evaluator, run_identity = factory(config=config, input_directory=args.input.resolve())
    options = config["search"]
    summary = calibrate(evaluator, args.output, space=space, run_identity=run_identity, resume=args.resume,
                        maxiter=options["maxiter"], maxls=options["maxls"],
                        ftol=options["ftol"], gtol=options["gtol"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
