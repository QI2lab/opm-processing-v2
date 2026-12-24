# Simulator readability audit

Reviewed `7f1f01b` on 2026-12-24 at 16:31 Arizona time. The review covered
the simulation package, simulator tests and shared fixtures. It was a static
review. The first three findings are the scope of the follow-up.

| # | Priority | Location | Finding and recommended change |
|---|---|---|---|
| 1 | High | [O3 scan](src/opm_processing/simulation/fields.py) | `o3_scan()` mixes optical preparation, detector section rendering, memory management and output calibration. Separate these operations and make convolution reuse explicit. |
| 2 | High | [Acquisition planning](tests/fixtures/optics.py) | `selected_outputs()` infers which stores to create from pytest internals and unrelated parameter names. Declare the required acquisitions with their cases. |
| 3 | High | [Saved acquisitions](tests/fixtures/optics.py) | `saved_acquisitions()` mutates the selected set. A later request can resubmit already written paths. Generate only missing outputs. |
| 4 | Medium | [O3 transfer](src/opm_processing/simulation/fields.py) | `_o3_channels()` changes arrays inside a frozen `O2Pupil`. Make the transition to the O3-filtered field explicit while retaining memory efficiency. |
| 5 | Medium | [Point sampling](src/opm_processing/simulation/optics.py) | `point_photon_rates()` interleaves deposition, support selection, coordinate transforms and rate calculation. Separate geometric indexing from evaluation. |
| 6 | Medium | [Camera likelihood](src/opm_processing/simulation/camera_likelihood.py) | One function validates inputs, groups and batches pixels, integrates Gaussian mass and sums Poisson probabilities. Isolate the probability calculations. |
| 7 | Medium | [Acquisition entry point](src/opm_processing/simulation/__init__.py) | `simulate_acquisitions()` uses a closure over later assignments and a Boolean writer key. Name the volume and projection outputs and separate writer setup from capture. |
| 8 | Medium | [Simulator writer](src/opm_processing/simulation/saving.py) | `simulation_writer()` mixes stage coordinates, dimensions, events and metadata. Isolate coordinate conversion and metadata preparation. |
| 9 | Medium | [O3 point response](src/opm_processing/simulation/fields.py) | `o3_psf()` returns three positional values with different units. Name the specimen axis, intensity cube and focal sum. |
| 10 | Low | [Cartesian reference](src/opm_processing/simulation/optics.py) | `cartesian_scan()` uses the Y extent to select X and names the photon-rate image `mean`. Use the matching axis and describe the quantity. The configured lateral extents agree. |
| 11 | Low | [Scan imports](src/opm_processing/simulation/optics.py) | Several callers import scan functions indirectly through `optics.py`. Prefer direct internal imports from the defining module. |

The coordinate types, backend selection, camera stages, geometry generators
and individual measurement functions are already well separated. Preserve
the shared OPM renderer, independent reference, upstream optics, memory
management and scientific assertions.
