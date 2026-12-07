"""Command-line interface for a single Polarism simulation."""
from __future__ import annotations

import tyro
import sys
import yaml

from polarism import Config, SimulationController, Sweep
from polarism.compute_engine import compute_engine
from polarism.config.validation import validate_config
from polarism.plugins import load_plugins


def main() -> None:
    """Run a single simulation or YAML-defined sweep from CLI options.

    ``--config`` selects the base YAML configuration; ``--sweep`` selects
    sweep parameters and optional sweep settings.

    Raises
    ------
    ValueError
        Raised when a path is missing after ``--config`` or ``--sweep``, or
        when sweep YAML lacks required mappings or names an unknown setting.
    """
    load_plugins()
    args = sys.argv[1:]
    sweep_path = None
    config_path = None
    if "--help" in args or "-h" in args:
        print("--config PATH  Base simulation YAML configuration")
        print("--sweep PATH   Sweep YAML with mode, parameters, and optional sweep settings")
    for option in ("--sweep", "--config"):
        for index, arg in enumerate(args):
            if arg == option or arg.startswith(f"{option}="):
                if arg == option:
                    if index + 1 >= len(args) or args[index + 1].startswith("--"):
                        raise ValueError(f"{option} requires a YAML path")
                    value = args[index + 1]
                    del args[index:index + 2]
                else:
                    value = arg.partition("=")[2]
                    if not value:
                        raise ValueError(f"{option} requires a YAML path")
                    del args[index]
                if option == "--sweep":
                    sweep_path = value
                else:
                    config_path = value
                break
    cfg = tyro.cli(Config, default=Config.from_yaml(config_path), args=args) if config_path else tyro.cli(Config, args=args)
    compute_engine.configure(cfg.compute_engine)
    if sweep_path is None:
        SimulationController(cfg).run()
    else:
        with open(sweep_path, encoding="utf-8") as handle:
            sweep_config = yaml.safe_load(handle) or {}
        if not isinstance(sweep_config, dict) or "parameters" not in sweep_config:
            raise ValueError("sweep YAML must contain a parameters mapping")
        settings = sweep_config.get("sweep", {})
        if not isinstance(settings, dict):
            raise ValueError("sweep YAML 'sweep' settings must be a mapping")
        for name, value in settings.items():
            if not hasattr(cfg.sweep, name):
                raise ValueError(f"Unknown sweep setting {name!r}")
            setattr(cfg.sweep, name, value)
        validate_config(cfg)
        Sweep(cfg, sweep_config["parameters"], mode=sweep_config.get("mode", "product")).run()
