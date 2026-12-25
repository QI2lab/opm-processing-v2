# Simulator readability re-audit, findings 10–11

Both remaining findings from the [original audit](SIMULATOR_READABILITY_2026-12-24_163154.md)
are closed. Earlier reviews covered [1–3](SIMULATOR_READABILITY_RECHECK_2026-12-24_164706.md)
and [3–9](SIMULATOR_READABILITY_RECHECK_2026-12-24_170535.md).

| # | Change | Verification |
|---|---|---|
| 10 | [Cartesian sampling](src/opm_processing/simulation/optics.py#L246) uses the corresponding Z, Y and X response margins and names the photon rates explicitly. `a3a86d2` | The existing analytical point test with a temporary 0.6 µm Y and 1.2 µm X half-extent failed at 488 and 637 nm on `9efef7d`. Both passed after the fix with the same 0.001 tolerance. The default equal extents also passed. |
| 11 | [Scan definitions](src/opm_processing/simulation/scan.py) supply the scan helpers, types and projection step check directly. The [package](src/opm_processing/simulation/__init__.py#L34) still exports `PROJECTION_STEP_UM`. `7d85006` | All simulator and test imports from `optics` refer to definitions in that module. The simulator and processing suites collected the same 3,714 test IDs in order. The separate acquisition generator collected 390 cases. |

Importing the simulator now loads pyOTF, Ryomen and SciPy. A fresh interpreter
confirmed that opm-v2, useq and napari stayed unloaded. The optional writer
and mirror imports remain local to the functions that use them.

All 105 focused GPU tests passed, including five fresh line-pair acquisitions.
Ruff and Git whitespace checks passed. The full generation and processing
matrices were collected only.
