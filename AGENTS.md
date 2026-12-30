# AGENTS.md

Normative engineering spec for contributors and coding agents working on this
repository: scope, layers, conventions, and where each rule is written down.

For the user-facing pitch and the worked examples, see
[README.md](README.md). This file does not duplicate it.

## Project

Neural Pair-Copula Constructions (NPCCs) for multivariate conditional density
estimation. Python >= 3.11, managed with `uv`.

The package builds on [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib)
1.0's extension points: `RosenblattBicop` is a `BicopBase`,
`ConditionalMargin` a `MarginBase`, `RosenblattVinecop` a `VinecopBase`, and
`RosenblattDist` a `VinedistBase`. The chain rule, `RosenblattChaincop`, is
the vine's competing decomposition of the same copula and extends no base:
pyvinecopulib has no chain-rule extension point, and `RosenblattDist` hosts
it, or a `RosenblattMixture` of either, through the members `VinedistBase`
calls by name. **Its conventions are this project's
conventions** wherever the two could differ — argument order, the fitting
idiom, module naming, the typing policy. Where this repository
departs, the departure is named below with its reason.

pyvinecopulib resolves from PyPI at `>=1.0.0`. It was pinned to a git
revision through the 1.0 pre-release, which is why `.github/workflows/ci.yml`
once installed Eigen and Boost; both the pin and that step are gone, and a
`uv sync` now fetches a wheel rather than building a C++ extension.

Re-pinning to git is a real option when a fix this package needs is not in a
release, but it is a cost — a source build in every CI leg and on every fresh
clone — so it wants a reason stated beside the pin. As of 1.0.0 there is none:
the open `1.0.1` work is a `TorchTllBicop` tie-breaking fix, and this package
touches neither that class nor the torch vine lane, importing only
`TensorPlacementMixin` from `pyvinecopulib.torch`.

## Commands

Everything goes through `make`; run `make help` for the list.

```bash
# Install: pick exactly one PyTorch flavor (cpu, cu126, cu128, cu130, cu132),
# optionally with the backend and experiment extras.
uv sync --extra cpu
uv sync --extra cu130 --extra backends --extra experiments

make check            # lint + format-check + numpydoc + codespell, then `ty`
make test             # pytest -n auto
make test-notebooks   # executes the notebooks; needs TABPFN_TOKEN
make hooks            # install the pre-commit hooks
```

`make check` and `make test` are what CI runs, `check` running before `test`. Both
must be zero-error before a pull request.

## The layers, and which way they depend

```text
  npcc/__init__.py                          the public re-export surface
      |
      +--> npcc.experiments   (extra: experiments -- pandas, matplotlib)
      |         |
      v         v
  npcc.core                                 estimators and contracts
      |   dist.py        RosenblattDist: margins + a copula
      |   chaincop.py    the chain rule      \  the two decompositions,
      |   vinecop.py     the vine            /  and mixture.py over either
      |   bicop.py       a vine's pair copula
      |   margin.py      ConditionalMargin, read off _quantile_table.py
      |   registry.py    backend names -> lazy factories
      |
      +--> npcc.core.backends               one adapter per third-party model
      |       tabpfn_quantile.py, tabicl.py, nori.py      i.i.d. learners
      |       _history.py  OneStepMargin                  forecasters' base
      |       timesfm.py, tsicl.py, timestral.py          forecasters
      |
      v
  pyvinecopulib.core                        the four extension points
```

Four rules, pinned by `tests/test_import_surface.py`:

1. **`import npcc` needs no optional extra.** Every non-TabPFN backend is
   reached through a registry factory that imports its adapter module *inside
   the function body*. That deferral is the whole of the guarantee, so
   `npcc.core.registry` must not import any `npcc.core.backends.*` module at
   module scope.
2. **An adapter module may import its own third-party package eagerly.** The
   module *is* that package's adapter; there is nothing to gain by deferring
   inside it. What must not happen is any other module importing it eagerly.
3. **`npcc.experiments` is above `npcc.core`** and the edge points one way.
   Nothing under `core` may name it.
4. **The two public surfaces agree.** `npcc.core.__all__` is a subset of
   `npcc.__all__`; the difference is exactly the concrete TabPFN backend
   leaf, `TabPFNQuantileBackend`, which lives in `npcc.core.backends`.

`matplotlib`, `pandas` and `sklearn` are **not** treated as optional in that
test, because each is also a transitive hard dependency — `matplotlib` of
pyvinecopulib, `pandas` and `sklearn` of `tabpfn`. Asserting their absence
would pin a fact about someone else's dependency tree.

## Module naming

- **An unprefixed module is an import path.** It holds one public thing, or a
  small coherent set of them: `bicop.py`, `vinecop.py`, `chaincop.py`,
  `mixture.py`, `dist.py`, `margin.py`, `controls.py`, `errors.py`,
  `registry.py`.
- **An underscore-prefixed module is internal, and is named for what it
  does** — `_placement.py`, `_interp.py`, `_trim.py`, `_crossfit.py`,
  `_forecast.py`, `_quantile_table.py`, `backends/_history.py` — following
  pyvinecopulib's `_<level>_<thing>` scheme.
- **Names inside an underscore-prefixed module carry no second underscore.**
  `_placement.py` exports `resolve_device`, not `_resolve_device`. The
  module's prefix already says "not an import path".
- A module docstring does not restate the file name.

## Code style

- **Formatter**: ruff — line length 80, indent width 2, target Python 3.11.
  `*.ipynb` is included, so the notebooks are linted too.
- **Linter**: ruff with `ANN`, `I`, `TC`, `PYI`, `PGH003`, `RUF022`,
  `RUF045`, `RUF100`, `ERA001`, under `preview`. `ALL` is not
  used: these sets complement `ty` rather than restating the prose rules here.
- **Type checker**: `ty`, with its off-by-default rules enabled. Requires
  `ty>=0.0.73` — an older one warns `unknown-rule` and silently checks less.
- Modern syntax: `X | Y` unions, `list[T]` / `dict[K, V]`, `match` where it
  reads better. `pathlib.Path` over `os.path`.
- **No bare `Any` in a signature.** A signature that must accept anything
  states its reason at the site with `# noqa: ANN401 - <reason>`, and
  `RUF100` fails the build when one goes stale. A body that computes may hold
  a local `Any` and return through `cast(...)`; an `Any` in a *signature*
  erases the type for every caller and is published contract text.
- **Do not suppress diagnostics.** `# noqa` and `# ty: ignore` name the rule
  they suppress and say why. `blanket-ignore-comment` and
  `respect-type-ignore-comments = false` in `[tool.ty.rules]`, plus
  pre-commit's `python-check-blanket-noqa`, enforce the naming half.
- **Comments are documentation, not history.** Aim them at whoever reads the
  code next: the constraint, the invariant, or why a non-obvious choice is
  required. The test — *would this comment still make sense in a file that had
  never had the bug?* If it only reads as a contrast with what the code used
  to do, it belongs in the commit message.
- **No commented-out code.** `ERA001` checks it.
- **No `print` in library code** — use `logging`. `npcc.experiments` is a CLI
  and prints on purpose.

## Estimator API shape

Inherited from pyvinecopulib, and not to be diverged from:

- **One argument order: the observations, then `controls`, then keyword-only
  whatever the object cannot infer.** `fit`, `select` and `from_data` take
  `(data, controls)` positionally; `var_types`, `x`, `weights` and the
  callbacks are keyword-only. A covariate matrix passed positionally binds to
  `controls`, which is why `bicop_controls` refuses an array in that slot
  with a message naming the order.
- **`fit` returns `self`; `from_data` constructs.** `RosenblattBicop()` must
  stay constructible with no arguments — `BicopBase.from_data` is
  `cls().select(...)`, which is how a vine fits one pair per edge.
- **Covariate layout is upstream's and is not widened at an entry point.**
  `(n,)` is refused because it says nothing about which axis is which;
  `covariate_row(x)` is the one reading the library names, for a single row
  shared across observations. One covariate per observation is a `(n, 1)`
  reshape, and it belongs to the *producer*, which computed `n` and can say
  which axis is which. An estimator only knows it received a covariate. This
  package widened `(n,)` at eight entry points once, and the cost was two
  contracts on one object: accepted on its own methods, refused on the
  inherited ones that call `prepare_covariates` themselves.
- **Configuration travels as a `ControlsLike`** — anything with `to_dict()`.
  A consumer reads the settings it owns and **refuses one it can neither
  honor nor delegate**, rather than dropping it silently. The same rule
  governs `supports_controls` / `supports_weights` / `supports_covariates`:
  a declared `False` means refuse, not ignore.
- **Capability flags are declared, not inferred**, and exist where a consumer
  reads them. Two default the *wrong* way for this package, so leaving either
  at its inherited value fails silently rather than loudly: `RosenblattBicop.supports_covariates` must be `True`, because
  `pair_eval` reads it *before* calling a leaf and a conditional pair is
  otherwise refused outright; and `RosenblattVinecop.supports_weights` must be
  `False`, because `VinecopBase` defaults it to `True` and weights ride in the
  controls, so the default accepts a weighted call and returns the unweighted
  fit. A leaf's signature is not what marks a pair conditional — the flag is.
- **Observation weights ride in the `ControlsLike`**, not in a `fit` argument.
  No `fit` / `select` / `from_data` in the stack takes `weights=`; each part
  refuses what it cannot honor through `supports_weights`. `var_type` and
  `support` travel beside `controls` on a margin's `fit` as *declarations*
  rather than configuration, and `ConditionalMargin` refuses both unless they
  say continuous and unbounded.
- **A per-call evaluation knob travels on the controls too**, because the base
  leaves no other route: `BicopBase`'s `pdf` / `cdf` / `hfunc*` / `hinv*` are
  dispatchers forwarding nothing but `x`, so a subclass keyword would have to
  come from a public override — and an override makes the `_*_raw` leaf beneath
  it unreachable, since every internal caller (`loglik`, the plot, each vine
  cascade) goes through the public member. `RosenblattBicop` therefore writes
  the six leaves and overrides none of their dispatchers; `batch_size`,
  `sinkhorn_iters` and `cdf_n_int` are settings. The same holds one level up:
  `RosenblattVinecop` changes its density in the `_logpdf` hook, which `pdf`,
  `logpdf` and `loglik` all go through, not in one of them.
- **A density and its `sample` describe one distribution**, on every class.
  A pair averages its two directions, a vine the `2 ** (d - 1)` orders it can
  be drawn in, a mixture its members, and each draw picks one at random. Both
  bases draw along one order and offer no hook for that choice, so
  `RosenblattBicop` and `RosenblattVinecop` override `sample`, which has no
  raw leaf to leave unreachable. What reads the same fit otherwise has a name
  that says so: `pair_average_logpdf`, `sample_along_order`. The experiments
  that scored those call them by name.
- **A pair copula carries its own `var_types`.** `RosenblattBicop` models no
  atoms, so it refuses a discrete declaration at both doors — `fit`, which the
  vine's engines reach first, and `with_var_types`, which they use to declare
  an edge once it is fitted. Refusing only in the all-continuous case would
  break the inverse-Rosenblatt cascade and the density plot, which call
  `with_var_types()` on every pair.

## Placement, layout, domain

Three separable steps on every input:

| step | where it runs | what it does |
|---|---|---|
| placement | the `_prep` hook | onto this estimator's dtype (`float64`) and device |
| layout | the `_layout` hook | which shapes are admissible |
| domain | `check_open_unit`, called from the `_prep_args` override | copula arguments into the open unit interval |

All three are hooks here. Upstream composes the first two and then applies its
own module-level `trim` inside `_prep_args`; `RosenblattBicop` **overrides**
`_prep_args` so `check_open_unit` runs in `trim`'s place. That is the single
site every evaluation member reaches, since `BicopBase` dispatches `pdf`,
`cdf`, `hfunc1/2` and `hinv1/2` through `_atoms`, which calls it first. The
grid methods, which take two axes rather than a pair argument, call it on each
axis.

Three rules that are easy to get wrong:

- **Place every argument, not just the copula ones.** Covariates are placed
  and never clamped — they are arbitrary reals — but they *are* placed, since
  they get concatenated with values that live on the estimator's device.
- **The `_prep` hook is upstream's `TensorPlacementMixin`**, and it must be
  mixed in **ahead** of the canonical base: all four bases already inherit
  `PlacementMixin`, so a mixin placed after one never wins the lookup and
  `_prep` silently becomes the array-API inference again. What
  `TensorPlacement` adds is only the *declaration* — `float64` on `_device`,
  through `_ref_tensor`, which is the mixin's second resolution step. None of
  these estimators is an `nn.Module`, so its first step (a registered tensor)
  finds nothing and its third (an empty CPU `float64`) would put a CUDA
  estimator's inputs on the host.
- **`_set_placement`, not `self._device = ...`**, so every construction path
  records the device the hook reads.
- The hook's `torch.as_tensor` is also what keeps a gradient across a dtype
  change *whatever torch is installed*. The array-API route delegates to
  `torch.asarray`, whose `requires_grad` default changed — silently `False`
  on torch 2.11, `obj.requires_grad` from 2.13.

`check_open_unit` **departs** from pyvinecopulib's `trim` in both halves, and the
second half is what makes the `_prep_args` override mandatory rather than
stylistic.

- It **rejects** a copula argument at or outside `{0, 1}`, where `trim` clamps
  silently. Every score reaching an npcc estimator comes from a probability
  integral transform, so an exact 0 or 1 is a defect upstream rather than a
  rounding artifact, and clamping would turn it into a plausible number and
  hide it.
- It **clamps at `eps`**, the caller's, where `trim` clamps at the working
  precision — about `1e-10` in `float64`. The inner regressors are fitted on
  `logit(u)`, where those two are some ten units of feature space apart, so
  inheriting `_prep_args` would quietly move every near-boundary answer. That
  is the half nothing else would catch, and `tests/test_bicop.py` pins it on
  the hook rather than through a density, which would only notice it where the
  density varies.

Neither half reaches a pair sitting inside a vine. `VinecopBase._prep_args`
runs upstream's `trim` at the vine's own entry points, before the cascade
builds anything, so the pair only ever sees legal interior values and a
vine distribution reaches the same clamp through the vine it holds. Closing
that gap would mean overriding `_prep_args` at the vine level, which is new
behavior and not a decision this file has made.

**One NumPy boundary.** Everything that hands a tensor to a third-party model
goes through `pyvinecopulib.core.extend.to_numpy`, which detaches and transfers and
adopts no dtype. Two kinds of site stay outside it, and both should: three
transfers in the Nori adapter *name* a dtype while moving (`to_numpy` would
hand the model float64 where it wants float32), and three in the TabPFN
adapter hand off to a CPU torch tensor rather than to NumPy, because that is
what the third-party call takes.

The way back is one function too: an adapter reads its model's quantiles
through `ConditionalMargin._quantile_rows`, and **states** the library's
orientation with `levels_first` rather than letting the shape decide. A chunk
with as many rows as there are levels is square, and reads either way.

## Settings and pseudo-observations

One target, `F_{Y | Z}`, in three settings: unconditional (`Z` constant,
`x=None`), i.i.d. regression (`x=X`), and one-step forecasting (`Z` the past
window). Its copula has two competing decompositions, the chain rule and the
vine, each alone or in a `RosenblattMixture`. The settings differ only in `Z`
and in the backend, so no estimator branches on the setting.

- **Every pseudo-observation is out of sample by default.** Whatever a level
  is fitted on — the margins' transforms, a vine tree's h-functions — is read
  through `fitted_cdf` (`ConditionalMargin.fitted_cdf`,
  `RosenblattBicop.fitted_hfunc1` / `fitted_hfunc2`), never through `cdf` or
  `hfunc*` at the training rows, which read each response off a context that
  holds it. An i.i.d. backend cross-fits over `pit_folds`, 5 by default,
  where `1` is the explicit in-sample choice; a chronological one reads them
  prequentially. A new level or decomposition reads its training responses
  the same way.
- **A backend declares its setting in the registry**:
  `requires_chronological_history` when its fit rows are a series, oldest
  first, and `supports_missing_history` when a `NaN` response row may stay in
  that series, a flag its margin class declares too. A chronological backend
  subclasses `OneStepMargin`, whose `fitted_cdf` is the prequential one; the
  recipe is the module docstring of `backends/_history.py`.
- **`context_length` is explicit.** It has no default, and a window longer
  than the model's maximum is refused rather than truncated.
- **One read-out for every grid.** A backend returns quantiles, at the
  requested levels or at its own fixed ones (`_native_levels`), and
  `_quantile_table.py` reads them with the same `QuantileTableConfig` settings
  for every backend. No backend tunes the smoothing, the tails or the levels
  for itself; one with a fixed grid refuses a configuration that would change
  its levels, beyond keeping a subset of them (`native_levels`).

## Docstrings and prose

- **numpydoc**, validated in `make lint`. Sections in the numpydoc order;
  every parameter and return value typed. Private methods are excluded.
- A free-form heading inside a docstring parses as a numpydoc section and then
  fails the order check. Use a **bold run-in heading** instead:
  `**Approach.** ...`.
- **American English**, enforced by codespell's `en-GB_to_en-US` builtin.
- **A banned-word list**, `.codespell-prose.txt`, ported from pyvinecopulib.
  Each entry carries its reason after a comma, which is what makes codespell
  suggest rather than auto-fix: the right replacement depends on the sentence.
  The list is the source of truth and is not repeated here — a rule that
  quotes its own banned words fails itself.
- `tests/test_prose.py` covers what a tokenizer cannot see: multi-word
  phrases, and banned words hiding inside identifiers. To use a banned word
  where it is the right word, wrap the lines in `# codespell:ignore-begin` /
  `-end`.
- **Error messages** read `f"{name} must <requirement>; got {actual}"`, name
  the offending class, and say what to do instead. A missing-extra message
  carries the `pip install npcc[<extra>]` hint.

## Testing

- All new code has tests under `tests/`. One file per topic, flat.
- **Every test's docstring states the defect it exists to prevent.** A test
  that only restates the code's happy path has no reason to exist.
- Tests run in parallel (`-n auto`); no shared mutable state. The
  `register_hermetic_backends` fixture pops what it registered on teardown.
- **A test that needs a GPU carries `@pytest.mark.cuda` and a `skipif`, and
  the mark goes on the parametrize *param*, not inside the body** — a mark
  applied from the body lands after collection and does neither. `-m "not
  cuda"` is a declared default in `addopts`, so `make test`, CI and a bare
  `pytest` all agree; `make test-cuda` is the way in. The `skipif` is what
  makes an explicit `-m cuda` safe on a machine without a device.
- **Every other test runs on the CPU, even where there is a GPU.** A run that
  does not select the `cuda` tests sees no CUDA device: `tests/conftest.py`
  hides it in `pytest_configure`, before anything queries it. An estimator
  given no device resolves to `cuda` wherever one exists, so without this
  each xdist worker would open a CUDA context of its own. A test therefore
  needs no `device="cpu"`, and one that wants the GPU says so with the mark.
- Use fixtures; avoid bare `assert` on floats — `pytest.approx` or
  `torch.testing.assert_close`.
- Tests import from the public namespaces, `npcc` or `npcc.core`, except where
  a test's subject is an internal module.
- **The suite is hermetic by default.** TabPFN is faked via a monkeypatched
  regressor, and a closed-form `Normal(0, 1)` quantile backend, which the
  reconstruction reproduces exactly, exercises the whole registry and vine
  cascade with no third-party model. A test that reaches a real model skips
  when its dependency or credentials are absent.
- A test that passes a wrong type on purpose says so in a comment and names
  the rule it suppresses.
- **Fix what you find.** A defect uncovered along the way is fixed, not
  annotated or worked around.

## Dependencies

- Runtime: `uv add <pkg>`. Dev/tooling: `uv add --group dev <pkg>`.
- Prefer lower bounds (`>=`); pin exactly only with a reason stated in a
  comment beside the pin.
- PyTorch extras (`cpu`, `cu126`, `cu128`, `cu130`, `cu132`) are mutually
  exclusive — never mix them. `make` exports `UV_NO_SYNC=1` so a bare
  `uv run` cannot silently reinstall a different flavor.
- Do not add backwards-compatibility shims or feature flags unless asked.

## Where each cross-cutting rule is written down

| Deciding | Read |
|---|---|
| whether a module gets an underscore | *Module naming* |
| whether an import may point somewhere | *The layers*, and `tests/test_import_surface.py` |
| where a new argument goes in a signature | *Estimator API shape* |
| what to do with a setting you cannot honor | *Estimator API shape* |
| whether to place, check, or clamp an input | *Placement, layout, domain* |
| how to get a tensor to a third-party model, or its quantiles back | *Placement, layout, domain* |
| what a new level or decomposition is fitted on | *Settings and pseudo-observations* |
| what a new backend declares, and what it subclasses | *Settings and pseudo-observations* |
| whether an `Any` is allowed | *Code style* |
| how to word an error | *Docstrings and prose* |
| whether a comment should exist | *Code style* |

The rule is stated once, where the link points, and nowhere else. If a
reviewer or a coding agent keeps repeating the same correction, update this
file rather than relying on tribal knowledge — but do not add ephemeral or
machine-local preferences here.
