"""Plugin modules must not be reused across project roots."""

import sys

import pytest

from polarism.plugins import load_plugins


def test_same_module_name_in_two_roots_is_rejected(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    for root, value in ((first, 1), (second, 2)):
        package = root / "polarism_plugins"
        package.mkdir(parents=True)
        (package / "collision.py").write_text(f"VALUE = {value}\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = {name: module for name, module in sys.modules.items()
              if name == "polarism_plugins" or name.startswith("polarism_plugins.")}

    try:
        assert load_plugins(first) == ["polarism_plugins.collision"]
        with pytest.raises(RuntimeError, match="already loaded from"):
            load_plugins(second)
        assert sys.modules["polarism_plugins.collision"].VALUE == 1
    finally:
        for name in list(sys.modules):
            if name == "polarism_plugins" or name.startswith("polarism_plugins."):
                del sys.modules[name]
        sys.modules.update(before)
