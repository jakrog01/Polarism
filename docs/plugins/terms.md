# Term plugins

A term adds one extra contribution to the condensate equation without
changing the built-in physics. Use it for a loss, a nonlinearity, or an
energy shift that the core model does not provide, for example two-photon loss
or a field-dependent detuning.

## Contract

A term has a category and one method. The category says how the returned real
coefficient enters `d psi / dt`:

| `category` | Contribution | Coefficient |
| --- | --- | --- |
| `"energy"` | `(-i / hbar) * E * psi` | `E` in meV |
| `"rate"` | `G * psi` | `G` in ps⁻¹ |

| Class attribute | Default | Meaning |
| --- | --- | --- |
| `category` | required | Selects energy or rate contribution. |
| `cuda` | `None` | Optional `CudaSnippet` for CUDA solvers. |

With Wigner noise, each `rate` term automatically adds a matched local noise
channel with population rate `|2G|`. The coefficient is evaluated after each
step; this is a local approximation for field-dependent rates. Channels add
without cancellation. `energy` terms add no noise.

```python
from polarism.model_terms import CudaSnippet, Term, register_term

POLARISM_PLUGIN_API = 2


@register_term("nonlinear-loss")
class NonlinearLoss(Term):
    category = "rate"

    cuda = CudaSnippet("-0.5 * alpha * rho", (("{REAL}", "alpha"),))

    def coefficient(self, field, reservoir, reservoir_fields, t):
        return -0.5 * self.params["alpha"] * abs(field) ** 2
```

Here `alpha` has units µm²/ps in 2D. This term adds `-(alpha / 2) |psi|² psi`, so the density of a homogeneous
field without other losses decays as `n0 / (1 + alpha * n0 * t)`.

`Term.__init__(params, grid, physics)` stores `self.params` (the dictionary
from the configuration), `self.grid`, and `self.physics` (`BatchPhysics`).
Override it only to precompute arrays. `coefficient(field, reservoir,
reservoir_fields, t)` is called at every solver stage with that stage's values:

- `field` is the canonical `(B, C, *S)` condensate array, with `C` equal to 1 or 2.
- `reservoir` is the reservoir object and `reservoir_fields` the stage's
  reservoir tuple, so `reservoir.get_active_density(reservoir_fields)` gives
  the active density at that stage.
- `t` is the stage time.

Return a real array broadcastable to `field`, or a scalar. Keep the result in
the field's precision (for example multiply by Python floats or by
`self.physics.get(name)`), so single-precision runs stay single precision.
Several terms are summed in configuration order.

### CUDA expression

`rk4-cuda` and `split-step-fft-cuda` require `Term.cuda` for every configured
extra term. `ifrk-fft-cuda` and `ifrk4-fft-cuda` require it only when a GPU
fixed-step fused path can run. CPU IFRK and adaptive IFRK use the generic
term interface and accept terms without a snippet. The optional
`CudaSnippet(expression, arguments)` supplies a C expression for the real
coefficient. `arguments` is a tuple of `(C type, name)` pairs; `{REAL}` in a
type becomes `float` or `double`. A pointer argument can also specify
`"shared"`, `"batched"`, or `"raw"` as a third item. The generator loads a
cell value for `"shared"` and `"batched"`; `"raw"` leaves the full pointer
available for explicit indexing and is the default for a pointer pair.
For `split-step-fft-cuda`, a `"shared"` pointer contains one value per spatial
cell (`S`), while a `"batched"` pointer contains `(B, C, *S)` values in
contiguous order. Spinor terms therefore require `(B, 2, *S)` for `"batched"`.
By default, values come from `self.params`. Override `cuda_values()` to
provide device arrays or values computed during initialization. Pointer
arguments receive contiguous device arrays. Scalar arguments accept floating
point or `int` values.

The expression can use `pre`, `pim`, `rho`, `n_active`, `n_inactive`, `x`, `y`,
`t_stage`, `member`, and `cell`. The coordinates are in µm. `cell` is the
spatial index within a member, and `member` is its batch index. The solver
evaluates the expression at every RK stage for RK solvers. `split-step-fft-cuda`
evaluates CUDA terms at the local step midpoint, first on the local field and
then on its midpoint predictor. Each solver adds the result according to the
term's `category`.

## Configure

Terms live in the top-level `terms` section, a mapping from registered name to
its parameters:

```yaml
terms:
  nonlinear-loss:
    alpha: 0.01
```

```python
cfg.terms = {"nonlinear-loss": {"alpha": 0.01}}
```

Unknown names are rejected at validation with the list of registered terms.
Sweep a parameter with `terms.<name>.<parameter>`, for example
`terms.nonlinear-loss.alpha`. The parameter must already be present in the
configuration. Term settings are group settings: members with different values run in
separate groups.

## Solver support

Terms are evaluated as part of the time integration, so they follow each
solver's own accuracy.

| Solver | Terms | How |
| --- | --- | --- |
| `rk4-fdm` | yes | added to `model.rhs` at every RK4 stage |
| `ip-rk4` | yes | added to the nonlinear right-hand side at every stage |
| `etd-rk2` | yes | added to the nonlinear right-hand side of predictor and corrector |
| `split-step-fft` | yes | built-in local half-step, extra factor `exp((G - iE/hbar) dt)` with a midpoint-evaluated coefficient, then another built-in half-step; second order in `dt` for density-dependent coefficients |
| `rk4-cuda` | with a `cuda` snippet | coefficient expression fused into each CUDA RK stage |
| `split-step-fft-cuda` | with a CUDA snippet | symmetric built-in half-steps around the midpoint-evaluated extra factor; second order in `dt` for density-dependent coefficients |
| `ifrk-fft-cuda`, `ifrk4-fft-cuda` | yes; CUDA snippet required for GPU fixed steps | evaluated at each RK stage |
| `rk4-fdm-fused` | no | rejected at validation |

A plugin solver that integrates with `model.rhs` supports terms automatically.
A solver with its own kernels reads `model.terms` and declares
`SolverCapabilities(terms=False)` until it implements them. `model.rhs` and
`model.extra_rhs(field, reservoir_fields, t)` return the contribution of the
extra terms; `model.extra_coefficients(...)` returns the summed `(E, G)`.
