"""Laser factory helpers."""
from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Union

import yaml

from polarism.config.simulation_parameters import LaserParameters
from polarism.config.validation import ConfigValidationError, _validate_laser_values
from polarism.laser.laser_registry import available_lasers

if TYPE_CHECKING:
    import numpy as np
    import cupy as cp
    from polarism.laser.abstract_laser import AbstractLaser


class LaserFactory:
    """Build laser objects from config data."""
    @staticmethod
    def create_laser(
        laser_config: LaserParameters,
        X: Union[np.ndarray, cp.ndarray],
        Y: Union[np.ndarray, cp.ndarray],
        precision: str = "double",
        grid=None,
    ) -> list[AbstractLaser]:
        """Create one or more lasers from the config.

        Uses the configured model and grid state.

        Parameters
        ----------
        laser_config : LaserParameters
            Laser profile, amplitude, width, delay in ps, and power_definition.
        X : numpy.ndarray or cupy.ndarray
            X coordinates in um, shape (nx,) or (ny, nx).
        Y : numpy.ndarray or cupy.ndarray
            Y coordinates in um; shape matches X, with zeros allowed in 1D.
        precision : str
            Floating precision, single or double.
        grid : object
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.

        Returns
        -------
        list[AbstractLaser]
            Configured laser objects.

        Raises
        ------
        ValueError
            If multiple mode has no file or an entry type is invalid."""
        if laser_config.mode == "multiple":
            if laser_config.config_file is None:
                raise ValueError(
                    "config_file must be provided for multiple laser mode."
                )

            return LaserFactory._create_multiple_lasers(laser_config, X, Y, precision, grid)

        return LaserFactory._create_single_laser(laser_config, X, Y, precision, grid)

    @staticmethod
    def _create_single_laser(
        laser_config: LaserParameters,
        X: Union[np.ndarray, cp.ndarray],
        Y: Union[np.ndarray, cp.ndarray],
        precision: str = "double",
        grid=None,
    ) -> list[AbstractLaser]:
        """Create one laser from the config."""
        laser_type = laser_config.laser_type
        laser_class = available_lasers.lookup(laser_type)
        if laser_type == "profile":
            return [laser_class(laser_config, X, Y, precision, grid)]
        return [laser_class(laser_config, X, Y, precision)]

    @staticmethod
    def _create_multiple_lasers(
        laser_config: LaserParameters,
        X: Union[np.ndarray, cp.ndarray],
        Y: Union[np.ndarray, cp.ndarray],
        precision: str = "double",
        grid=None,
    ) -> list[AbstractLaser]:
        """Create all lasers listed in the config file."""
        with open(laser_config.config_file, "r") as f:
            data = yaml.safe_load(f)

        lasers = []
        for i, item in enumerate(data.get("lasers", [])):
            item = {**item}
            for field, value in laser_config.entry_overrides.get(i, {}).items():
                if field.startswith("extra."):
                    key = field[6:]
                    if key in item and key not in {f.name for f in fields(LaserParameters)}:
                        item[key] = value
                    else:
                        item["extra"] = {**item.get("extra", {}), key: value}
                elif field.startswith(("profile.", "envelope.")):
                    mapping, key = field.split(".", 1)
                    current = item.get(mapping, getattr(laser_config, mapping))
                    if key == "type":
                        from polarism.sweep_config import _mapping_with_type
                        item[mapping] = _mapping_with_type(current, value, mapping)
                    else:
                        item[mapping] = {**current, key: value}
                else:
                    item[field] = value
            laser_type = item.get("laser_type")
            if laser_type is None:
                raise ValueError(
                    f"Laser entry {i} in '{laser_config.config_file}' "
                    f"is missing 'laser_type'."
                )
            try:
                laser_class = available_lasers.lookup(laser_type)
            except ValueError as exc:
                raise ValueError(
                    f"Laser entry {i} in '{laser_config.config_file}': {exc}"
                ) from exc
            known = {f.name for f in fields(LaserParameters)}
            extra = {
                **laser_config.extra,
                **item.get("extra", {}),
                **{k: v for k, v in item.items() if k not in known},
            }
            individual_config = LaserParameters(**{
                **vars(laser_config),
                **{k: v for k, v in item.items() if k in known},
                "extra": extra,
            })
            try:
                _validate_laser_values(individual_config, X.ndim, validate_profile=True)
            except ConfigValidationError as exc:
                raise ConfigValidationError(
                    f"Laser entry {i} in '{laser_config.config_file}': {exc}"
                ) from exc
            if laser_type == "profile":
                lasers.append(laser_class(individual_config, X, Y, precision, grid))
            else:
                lasers.append(laser_class(individual_config, X, Y, precision))
        return lasers
