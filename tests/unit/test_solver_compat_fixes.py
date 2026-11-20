"""Compatibility checks for unsupported physics and split-step accuracy."""

import pytest

from polarism.model_terms import CudaSnippet, available_terms
from polarism.solver.solver_compatibility import SolverCompatibilityError, check_solver_compatibility
from tests.unit.conftest import small_config


@pytest.mark.parametrize("method", ["split-step-fft", "etd-rk2", "split-step-fft-cuda"])
def test_nonzero_eta_is_rejected(method: str) -> None:
    cfg = small_config(solver__method=method, physics__kinetic_relaxation_eta=0.3)

    with pytest.raises(SolverCompatibilityError, match="kinetic_relaxation_eta"):
        check_solver_compatibility(cfg)


@pytest.mark.parametrize("method", ["split-step-fft", "split-step-fft-cuda"])
def test_extra_terms_warn_about_first_order(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class ExtraTerm:
        cuda = CudaSnippet("0.0")

    monkeypatch.setitem(available_terms, "test-extra", ExtraTerm)
    cfg = small_config(solver__method=method)
    cfg.terms = {"test-extra": {}}

    with pytest.warns(UserWarning, match="density-dependent extra terms.*first order in dt"):
        check_solver_compatibility(cfg)
