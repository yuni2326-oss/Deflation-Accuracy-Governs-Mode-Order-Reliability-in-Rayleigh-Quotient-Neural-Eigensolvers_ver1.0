# Deflation accuracy governs mode-order reliability in Rayleigh-quotient neural eigensolvers

Code and data for the benchmark study. This repository is the computational artifact: the
solver package, every committed result it produced, and the regression suite that checks the
two against each other.

**The manuscript is not in this repository.** It is under review. What is here is everything
needed to re-derive the numbers it reports.

## What is in here

```
eigen_benchmark/
  problems/    P1 cantilever beam, P2 annular plate, P3 rotational-spring interface,
               P4 L-shaped elasticity — each defines one weak form and nothing else
  bases/       classical trial spaces (B-spline, Legendre, Chebyshev, monomial, Hermite FEM)
  neural/      Rayleigh-quotient solvers, the sequential deflation arms, span diagnostics
  drivers/     one entry point per experiment; each writes a CSV and a JSON manifest
  render/      turns the committed CSVs into the paper's tables and figures
  tests/       the regression suite

docs/_generated/data/paper2/    56 CSV, 21 JSONL (per-seed records), 8 NPZ, 36 manifests
docs/_generated/fig/paper2/     the figures, regenerated from the same CSVs
```

Every CSV has a sibling `manifest_*.json` carrying the git SHA, timestamp, library versions,
platform and working precision of the run that wrote it. Where a run stores per-seed mode
shapes (`*_shapes.npz`), its cells can be re-scored without re-solving.

## Running it

```bash
pip install numpy scipy mpmath matplotlib pytest    # classical results, tables, figures
pip install torch                                   # neural arms only

PYTHONPATH=. python -m pytest eigen_benchmark/tests -q
```

The suite runs against the committed data and needs no GPU. A handful of checks skip: those
are the ones that read the manuscript, and they state that reason rather than fail. That is the
only difference between this repository and the development tree.

Regenerating results, rather than checking them:

```bash
PYTHONPATH=. python -m eigen_benchmark.drivers.run_p1     # classical, minutes
PYTHONPATH=. python -m eigen_benchmark.drivers.run_p3     # mpmath root-finding, ~20 min
PYTHONPATH=. python -m eigen_benchmark.drivers.run_p1_neural   # GPU, hours
PYTHONPATH=. python -m eigen_benchmark.drivers.render_paper          # tables and figures
```

`render_paper` regenerates every table and figure from the committed CSVs. With the manuscript
present it also injects them and, under `--check`, reports whether the committed tables still
match the data — the check that makes a stale number a build failure rather than a reading
error. Without the manuscript it renders and says so, which is what happens here.

## Precision

Classical solves and references run at float64, with mpmath at dps = 50 where a root-finding
step needs it. The reduced-precision study deliberately runs the two projection arms at
float32 and bfloat16; each row and each manifest records the working precision it used.

## Environment the committed artifacts came from

| | |
|---|---|
| CPU | 10× Cortex-X925 + 10× Cortex-A725, aarch64 |
| GPU | NVIDIA GB10 (neural arms only) |
| Python | 3.12.3 |
| NumPy / SciPy / mpmath | 2.1.0 or 2.5.0 / 1.17.1 or 1.18.0 / 1.3.0 |
| PyTorch | 2.12.0a0 (NGC 26.04) |

Two NumPy/SciPy combinations appear because the host environment was upgraded mid-study. Each
manifest records which combination produced its artifact; nothing in the results depends on
the difference, and the suite runs against the committed data under either.

## License

See `LICENSE`.
