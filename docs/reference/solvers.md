# Solver reference

Choose a solver from its supported physics and numerical cost. This matrix is read from the `SolverCapabilities` declarations of every registered built-in solver; plugin solvers add their own declarations.

`S` is `(nx,)` for 1D and `(ny,nx)` for 2D. Built-in solvers operate on canonical condensate fields `(B,C,*S)` and reservoir fields `(B,C_R,*S)`. `B` is the batch size. The `cuda` suffix identifies a GPU-optimized implementation; availability and CPU fallback vary by method. See [Running on GPUs](../user-guide/running-on-gpus.md).

## Declared capabilities

| Solver | Components | Dimensions | Grid boundaries | Reservoirs | Custom reservoirs | Adaptive |
| --- | --- | --- | --- | --- | --- | --- |
| `rk4-fdm` | 1, 2 | 1, 2 | closed-interval, periodic | single, double, quadratic-double, none | quantitative | no |
| `rk4-fdm-fused` | 1 | 1, 2 | closed-interval, periodic | single, double, quadratic-double | quantitative | no |
| `rk4-cuda` | 1, 2 | 1, 2 | closed-interval, periodic | single, double, quadratic-double, none | unsupported | no |
| `split-step-fft` | 1, 2 | 1, 2 | periodic | single, double, quadratic-double, none | quantitative | no |
| `split-step-fft-cuda` | 1, 2 | 1, 2 | periodic | single, double, quadratic-double, none | quantitative | no |
| `etd-rk2` | 1, 2 | 1, 2 | periodic | single, double, quadratic-double, none | quantitative | no |
| `ip-rk4` | 1, 2 | 1, 2 | periodic | single, double, quadratic-double, none | quantitative | no |
| `ifrk-fft-cuda` | 1, 2 | 1, 2 | periodic | single, double, quadratic-double, none | quantitative | yes |
| `ifrk4-fft-cuda` | 1, 2 | 1, 2 | periodic | single, double, quadratic-double, none | quantitative | no |

All listed reservoir combinations are declared quantitative. `rk4-fdm-fused` excludes `none` and spinors. `rk4-cuda` rejects plugin reservoirs. Other methods declare quantitative support for them, although a plugin must implement the relevant reservoir interface correctly.

| Solver | Potential | Kinetic relaxation | Dispersion | Terms | Wigner noise | Coherent drive | Time-varying potential |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rk4-fdm` | yes | yes | parabolic | yes | yes | yes | yes |
| `rk4-fdm-fused` | yes | yes | parabolic | no | yes | no | no |
| `rk4-cuda` | yes | yes | parabolic | yes | yes | yes | yes |
| `split-step-fft` | yes | no | any registered | yes | yes | no | yes |
| `split-step-fft-cuda` | yes | no | parabolic | yes | yes | yes | yes |
| `etd-rk2` | yes | no | any registered | yes | yes | yes | yes |
| `ip-rk4` | yes | yes | any registered | yes | yes | yes | yes |
| `ifrk-fft-cuda` | yes | yes | parabolic | yes | yes | yes | yes |
| `ifrk4-fft-cuda` | yes | yes | parabolic | yes | yes | yes | yes |

All methods also accept `noise.stochastic: none`. A nonzero `kinetic_relaxation_eta` with a solver that does not implement it is rejected by the compatibility check. Fused CUDA term paths require a `CudaSnippet`; fixed-step IFRK requires one only when its fused GPU path is selected. Solvers using `{"*"}` for dispersion read any registered model; others accept only `parabolic`. Solver compatibility checks reject unsupported grid, component, reservoir, dispersion, term, coherent drive, nonzero potential, potential envelope and noise combinations.

Wigner noise automatically includes separate contributions from plugin `rate` terms and kinetic relaxation. With nonzero eta, it requires a periodic grid. The eta noise follows each solver's Laplacian: five-point differences for `rk4-fdm`, `rk4-fdm-fused`, and `rk4-cuda` by default; isotropic nine-point differences for `rk4-cuda` when selected; spectral `k²` for `ip-rk4`, `ifrk-fft-cuda`, and `ifrk4-fft-cuda`. Its local density weighting matches the uniform vacuum exactly only for spatially constant active density; varying density is an approximation. Closed-interval eta remains available when stochastic noise is off.

## Accuracy and cost

| Method | Time method and spatial operator | Cost and use |
| --- | --- | --- |
| `rk4-fdm` | Fourth-order RK4, finite-difference Laplacian | Reference CPU baseline; four stage evaluations per step and a restrictive explicit `dt` on fine grids. |
| `rk4-fdm-fused` | RK4, optimized finite differences | Lower overhead for scalar fields; fewer supported features. |
| `rk4-cuda` | RK4, finite differences in fused CUDA kernels | GPU path for periodic or closed-interval grids; explicit stability limit remains. Uses a whole-step shared-memory tile when it applies, otherwise staged kernels. |
| `split-step-fft` | Second-order Strang splitting, FFT kinetic step | Periodic grid only; large steps can be efficient, but check splitting error. |
| `split-step-fft-cuda` | Second-order Strang splitting, cuFFT | Fast GPU path on periodic grids; scalar and spinor paths keep ψ in Fourier space between steps. |
| `etd-rk2` | Second-order exponential time differencing, FFT | Periodic grid; predictor-corrector reservoir coupling. |
| `ip-rk4` | Interaction-picture RK4, FFT | Periodic grid, broad physics support. |
| `ifrk-fft-cuda` | Lawson interaction-picture RK, FFT | Periodic grid; selectable order and adaptive substeps; more FFTs at higher stage counts. |
| `ifrk4-fft-cuda` | Fixed Lawson RK4 alias | Equivalent to `ifrk-fft-cuda` with `tableau: rk4`. |

With extra terms, split-step composes a built-in local half-step, an extra-term step with midpoint-evaluated coefficients, and another built-in local half-step. This symmetric local composition retains second order in `dt` when built-in and extra coefficients both depend on density.

Spatial discretization and time integration contribute separate errors. Check convergence in `grid.nx`, `grid.ny` and `solver.dt` in ps on representative physics. White-noise initial fields contain high wave numbers and can reduce the observed order of spectral Lawson methods. The explicit FDM methods warn when `dt` may exceed kinetic, diffusion or relaxation stability estimates. For a closed-interval grid, choose an FDM method; spectral methods require periodic boundaries. A periodic grid with a complex absorbing potential can model an open region.

## Lawson tableaus and adaptive stepping

`ifrk-fft-cuda` and `ifrk4-fft-cuda` support an optional radial Fourier cutoff, `solver.k_max_um`, for scalar fixed steps in 1D and 2D. The Lawson stages, initial field, and stochastic increments are projected onto the retained modes. The pump, reservoir, and potential are evaluated on the full grid. The cutoff supports CAP absorption and requires a boundary strategy with no after-step action.

| `solver.tableau` | Main order | Stages | Embedded error order | Adaptive allowed |
| --- | ---: | ---: | ---: | --- |
| `rk4` | 4 | 4 | none | no |
| `dp5` | 5 | 7 | 4 | yes |
| `dop853` | 8 | 12 | 5 and 3 | yes |
| `vern7` | 7 | 10 | 6 | yes |
| `vern9` | 9 | 16 | 8 | yes |

Only `ifrk-fft-cuda` declares adaptive stepping. Set `solver.adaptive = True` and choose an embedded tableau. `solver.dt` remains the sampling schedule tick in ps; the controller takes controlled substeps within it. Adaptive mode requires stochastic noise off, an absorption strategy with no after-step action, positive finite `rtol`, nonnegative finite `atol`, and a positive finite `dt_max` in ps when supplied. Single precision needs `rtol ≥ 1e-5`. Higher-order tableaus cost more stages and FFTs per step; they can save work for smooth fields and tight tolerances. Start with RK4 or the split-step method and measure convergence before choosing a larger tableau.

The generic fixed-step spinor IFRK path caches one complex phase array of shape
`(M, 2, 2, *S)` per distinct `(fraction, h)` tableau pair. The cache can hold
up to 68 such arrays with `vern9`; include this cost in CPU or generic GPU
memory estimates. Adaptive mode does not retain these phases.

## RK4 CUDA laplacian

`rk4-cuda` reads `solver.laplacian`:

| Value | Stencil | Requirement |
| --- | --- | --- |
| `five-point` | Three-point in 1D, five-point in 2D | Default. |
| `isotropic-9pt` | Nine-point isotropic 2D Laplacian | Two dimensions and square cells, `dx = dy` in µm. Spinor fields require a CUDA GPU. |

The nine-point choice reduces direction-dependent spatial error. It represents the same kinetic operator. Scalar fields support it on CPU and GPU; spinor fields support it on GPU only. Compare grid convergence after changing the stencil. Other methods reject this option.

## Batched runs

All built-in solvers accept a leading member axis. `rk4-fdm` and `rk4-fdm-fused` apply stencils on the last spatial axes. `split-step-fft`, `ip-rk4` and `etd-rk2` use batched FFT and array operations. `rk4-cuda` runs all members in one launch, with the whole-step tiled kernel for scalar fields when it applies (single, double or quadratic-double reservoir, no plugin terms, drive or time-varying potential, single precision or a GPU with full-rate FP64, and a tile that fits in shared memory) and staged kernels otherwise; `split-step-fft-cuda` and the Lawson CUDA solvers use batched cuFFT and fused paths for supported built-in reservoirs. Plugin or diffusive reservoirs may take a generic path. Shared potential and pump arrays have shape `S`; member-varying inputs have shape `(B,1,*S)`. See [Parameter sweeps](../user-guide/parameter-sweeps.md) for batch setup.
