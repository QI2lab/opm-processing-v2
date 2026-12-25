# Simulator readability re-audit, findings 3–9

Reviewed each finding against the [original audit](SIMULATOR_READABILITY_2026-12-24_163154.md).
The [first re-audit](SIMULATOR_READABILITY_RECHECK_2026-12-24_164706.md) covered
findings 1–3. This review starts at `79b5a5d` and includes changes through `0cd0dcc`.

| # | Review | Verification |
|---|---|---|
| 3 | [Saved acquisitions](tests/fixtures/optics.py#L159) keeps the selected plan immutable and submits only missing outputs. The fix in `fc30970` still holds. | A late stage request created one new store. The mirror files kept their original hashes and timestamps. Both stores contained identical camera frames. |
| 4 | [O3 filtering](src/opm_processing/simulation/fields.py#L417) returns a coherent transfer. Applying it creates new channels and releases the O2 pupil before 3D propagation. `b0dfc5a` | At 488 and 637 nm the specimen axis, full 315³ intensity cube and focal sum matched the previous values byte for byte. |
| 5 | [Point sampling](src/opm_processing/simulation/optics.py#L167) separates the bracketing voxels and detector indices from photon-rate evaluation. `cbf14fe` | At 488 nm, uniform illumination and 0.4 µm steps, the sampled indices and rates for all 32 emitters matched byte for byte. |
| 6 | [Camera likelihood](src/opm_processing/simulation/camera_likelihood.py#L59) separates photon-count groups, conditional ADC probabilities and Poisson mixing. `9cd07a8` | Six tests passed at 24 and 240 photons. These check readout moments, total probability, mean and variance across all 65,536 codes with uniform and variable column gain. |
| 7 | [Acquisition capture](src/opm_processing/simulation/__init__.py#L116) uses separate volume and projection writers. Each ROI renders once and releases its planes before the next ROI. `335fa72` | Five fresh line-pair stores matched the camera frames pixel for pixel. Mirror and stage used 0.5 and 10 ms. Projection used 0.5 ms. |
| 8 | [Saving](src/opm_processing/simulation/saving.py#L161) separates the stage XYZ transform and acquisition metadata from event and writer setup. `d5abc72` | All 79 writer units passed, including the XYZ commands at all 16 mosaic positions, volume axis order and 2D projection metadata. |
| 9 | [O3 response](src/opm_processing/simulation/fields.py#L456) names the specimen axis, intensity cube and focal sum. All simulator and test callers use named fields. `0cd0dcc` | The two O3 responses, 488 nm binned volume and projection, emitter positions and MTF window extents matched byte for byte. |

All seven findings are closed. The two low-priority findings, 10 and 11,
remain outside this review.

On the RTX 3090, 96 distinct repository tests passed. The six optics cases
included centering and normalization at both wavelengths, the centered
point image and the full 1,900 × 256 distributed-emitter scan at 488 nm,
0.4 µm and uniform illumination. The first distributed-emitter run stopped
during napari cache setup. It passed on rerun with cache access.

The five line-pair integrations and the temporary late-request check passed
again on `0cd0dcc` with fresh stores. The byte comparisons also used a
temporary script. Ruff and Git whitespace checks passed. The full simulator
matrix and downstream processing tests were outside this run.
