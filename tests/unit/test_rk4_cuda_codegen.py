"""Textual identity gate for all pre-4c rk4-cuda source variants."""

import hashlib
import json
import re
from itertools import product

import pytest

from polarism.solver.rk4_cuda_solver import (
    build_flat_1d_sources,
    build_kernel_source_1d,
    build_tiled_1d_kernel_source,
    build_tiled_kernel_source,
    _fused_noise_source,
    _extend_cuda_source,
    _without_reservoir,
    _require_int32_indexing,
    build_spinor_step_source,
)
from polarism.model_terms import CudaSnippet


HASHES = {'flat:1:single': 'dd7acaed0bdccfbaf66ed732672c77a94ed4776991c21d13e7ed432bafa0c1fd', 'flat_graph:1:single': 'f3f35c305452e7ce81842e3d948c9e21fe3874f05911ed846722a3cf7e49af4c', 'tiled:1:single': '38c00bff59e920309be9e004b15f7515919301984b54f2ab365879ecbe44c92d', 'flat:1:double': '1f31dd60846fd86cfeb8994d5049a7f1b836c12d3cc957cb72e6df6bc2f56c11', 'flat_graph:1:double': '1fdf1dcad65e45acb55d72168f4047c68abd4b66b1a0e80042bf6cb7c1f389ad', 'tiled:1:double': '4c9c22e505544e1706a3e97fbed4f641c107df60323bcb80b0eaa94e11b79a2e', 'flat:1:quadratic-double': '9818f09e3d45472c0a48e9314326a06558a5dc2c757488296e4643b526fc5975', 'flat_graph:1:quadratic-double': '84b305da0373a9ed99ddf03439d3caa1bf0a37e5522d78c6b20997c550f2354b', 'tiled:1:quadratic-double': '8ed97f09e1578cd0212a77a8526bd61e4050184ee1bd368e0dff3d627b5889ef', 'flat:2:single': '50fa6644f6751d103043c1e6c9e7baa67f9c276c22e70e17e790ae6ea3d1f8de', 'flat_graph:2:single': '6c275fe91083287ae4a020a697acfc80815b747fc5aa20a93a67e4e9da61681a', 'tiled:2:single': '0eb5f95b818ba72dd475e2050dca1b5fd7d166f23fa4c4a030d157db58cc59ce', 'flat:2:double': 'ff6db4b40feb8a8af4f283429bf2234d37a8420e4a1de59056dabb13224b5f88', 'flat_graph:2:double': '56b55eca7efbff755f4edd1b8157b43615ac767122beb6fb7333b2181199a3ad', 'tiled:2:double': '5c55d7e80d77c0b5b2b233fc62e94e434eec84cfb54c55abe1f4f67e8c7e59cb', 'flat:2:quadratic-double': 'e3db061fb612cbe883a2b9cdca8946189c3ef2b21ce0c5b6de45a9f04738cd0f', 'flat_graph:2:quadratic-double': 'd89b6a267056ee22dd8c666dfbce2905a5ea1372c96e7309255a9dc9ea25831b', 'tiled:2:quadratic-double': '0d94b6a1e67e201c5453e28f4ffa5bda3cc7cd24f32d780c33366e83df4eceef'}
BATCH_FIELDS = (
    "hbar", "m_eff", "g_C", "g_R", "g_I", "R", "gamma_C", "gamma_R",
    "gamma_I", "gamma_A", "R_IA", "R_AI", "kappa",
    "kinetic_relaxation_eta", "reservoir_diffusion_R",
    "reservoir_diffusion_A", "reservoir_diffusion_I",
)


def sources():
    """Yield each existing source variant without creating a CUDA context."""
    for ndim, reservoir, boundary, real, batched in product(
        (1, 2), ("single", "double", "quadratic-double"),
        ("periodic", "closed-interval"), ("float", "double"), (False, True),
    ):
        field_sets = (((),) if not batched else
                      (((),) + tuple((field,) for field in BATCH_FIELDS) + (BATCH_FIELDS,)))
        laplacians = ("five-point",) if ndim == 1 else ("five-point", "isotropic-9pt")
        for fields, laplacian in product(field_sets, laplacians):
            stem = f"{ndim}:{reservoir}:{boundary}:{real}:{int(batched)}:{','.join(fields)}:{laplacian}"
            if ndim == 1:
                flat = build_flat_1d_sources(boundary, real, reservoir, batched, fields)
            else:
                flat = build_kernel_source_1d(boundary, real, reservoir, laplacian,
                                              batched=batched, physics_fields=fields)
            for stage, source in enumerate(flat):
                yield f"flat:{stem}:{stage}", source
                graph_source = source.replace(
                    f"const {real} pump_scale,",
                    f"const {real}* pump_scales, const int pump_index,",
                )
                graph_source = re.sub(r"\bpump_scale\b",
                                      "pump_scales[pump_index]", graph_source)
                yield f"flat_graph:{stem}:{stage}", graph_source
            for complex_potential, graph in product((False, True), repeat=2):
                if ndim == 1:
                    source = build_tiled_1d_kernel_source(
                        boundary, real, reservoir, 32, complex_potential, graph,
                        batched, fields,
                    )
                else:
                    source = build_tiled_kernel_source(
                        boundary, real, reservoir, laplacian, 16, 8,
                        complex_potential, graph, batched, fields,
                    )
                yield f"tiled:{stem}:{int(complex_potential)}:{int(graph)}", source


def test_existing_sources_are_textually_identical():
    """Compare every source to the baseline hash saved before the refactor."""
    rendered = dict(sources())
    groups = {}
    for key, source in rendered.items():
        group = ":".join(key.split(":")[:3])
        groups.setdefault(group, {})[key] = source
    actual = {group: hashlib.sha256(json.dumps(items, sort_keys=True,
                      separators=(",", ":")).encode()).hexdigest()
              for group, items in groups.items()}
    assert actual == HASHES


def test_fused_noise_source_uses_final_density_and_graph_step():
    for reservoir, active in (("single", "nR_out[tid]"),
                              ("double", "nA_out[tid]"),
                              ("quadratic-double", "nR_out[tid]")):
        for real, batched, graph in product(("float", "double"),
                                            (False, True), (False, True)):
            source = build_kernel_source_1d("periodic", real, reservoir,
                                            batched=batched)[2]
            fused = _fused_noise_source(source, real, reservoir, batched, graph)
            assert "philox4x32(&a, &b, &c, &d" in fused
            assert "unsigned int d = 1U;" in fused
            assert active in fused
            assert ("noise_step_base[0] + noise_step_offset" in fused) == graph
            assert ("const int noise_member = member;" in fused) == batched


def test_plugin_expression_renders_fixed_local_names_and_arguments():
    snippet = CudaSnippet("-alpha * rho + field[cell]", (
        ("{REAL}", "alpha"), ("const {REAL}*", "field"),
    ))
    term = type("LocalTerm", (), {"category": "rate", "cuda": snippet})()
    source = _extend_cuda_source(
        build_kernel_source_1d("periodic", "float", "single")[0],
        "float", "single", False, (term,), True, True,
    )
    assert "const float pre = psi[2*tid];" in source
    assert "const float n_active = nR_val;" in source
    assert "const float* term_0_field" in source
    assert "float term_0_alpha" in source
    assert "(-term_0_alpha * rho + term_0_field[cell])" in source
    assert "V_re[tid] * potential_scale + V_cap_re[tid]" in source
    assert "drive_scale * drive_im[tid]" in source


def test_cuda_array_layouts_render_local_values():
    snippet = CudaSnippet("shared_mask + member_mask", (
        ("const {REAL}*", "shared_mask", "shared"),
        ("const {REAL}*", "member_mask", "batched"),
    ))
    term = type("LocalTerm", (), {"category": "energy", "cuda": snippet})()
    source = _extend_cuda_source(
        build_kernel_source_1d("periodic", "double", "single", batched=True)[0],
        "double", "single", True, (term,), False, False,
    )
    assert "term_0_shared_mask_arg[cell]" in source
    assert "term_0_member_mask_arg[tid]" in source
    assert "term_0_shared_mask + term_0_member_mask" in source


def test_none_sources_have_no_reservoir_state_or_equations():
    for ndim, batched, real in product((1, 2), (False, True), ("float", "double")):
        originals = (build_flat_1d_sources("periodic", real, "single", batched)
                     if ndim == 1 else build_kernel_source_1d(
                         "periodic", real, "single", batched=batched))
        for source in originals:
            rendered = _without_reservoir(source, real)
            assert "nR[" not in rendered
            assert "nR0[" not in rendered
            assert "k_nR[" not in rendered
            assert "dnR_dt[" not in rendered
            assert "nR_out[" not in rendered
            assert "lap_nR" not in rendered
            assert f"const {real} ({real})0" not in rendered


def test_batched_hbar_drive_uses_member_constant():
    term = type("LocalTerm", (), {"category": "rate",
                                  "cuda": CudaSnippet("-(real)0.1 * n_active")})()
    for ndim, real in product((1, 2), ("float", "double")):
        flat = (build_flat_1d_sources("periodic", real, "single", True, ("hbar",))
                if ndim == 1 else build_kernel_source_1d(
                    "periodic", real, "single", batched=True, physics_fields=("hbar",)))
        for source in flat:
            extended = _extend_cuda_source(source, real, "single", True, (term,), True, True)
            body = extended.split(") {", 1)[1]
            assert not re.search(r"\binv_hbar\b", body)
            assert "inv_hbar_member * drive_scale * drive_im[tid]" in body
            assert "V_cap_im[potential_offset + spatial]) * inv_hbar_member" in body


def test_invalid_variants_raise_value_error():
    with pytest.raises(ValueError, match="reservoir_type"):
        build_tiled_kernel_source("periodic", "double", "none", "five-point", 16, 8, False)
    with pytest.raises(ValueError, match="reservoir_type"):
        build_tiled_1d_kernel_source("periodic", "double", "none", 32, False)
    with pytest.raises(ValueError, match="Invalid spinor"):
        build_spinor_step_source("double", 16, 8, True, 7, 2)


def test_int32_index_guard():
    _require_int32_indexing((1, 2, 2 ** 14, 2 ** 14))
    with pytest.raises(ValueError, match="32-bit"):
        _require_int32_indexing((4, 2, 2 ** 14, 2 ** 14))
