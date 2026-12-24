# Simulator readability re-audit, findings 1–3

Reviewed `aa4bcc9` and `fc30970` against the [original audit](SIMULATOR_READABILITY_2026-12-24_163154.md)
at `7f1f01b`. All three findings are closed within the scope below. Findings
4–11 remain open.

| # | Code review | Verification |
|---|---|---|
| 1 | [O3 scan](src/opm_processing/simulation/fields.py#L595) prepares the intensity OTF once. Each section uses one widefield convolution for every detector position or one convolution per nonempty sheet window. The transfer is released before plane calibration. | At 488 nm, uniform lateral illumination and 0.4 µm steps, all 15 light-sheet and 15 widefield line-pair planes matched the original scan byte for byte. The comparison included scan positions, detector axes, shape, dtype and optical rates. |
| 2 | [Acquisition planning](tests/fixtures/optics.py#L142) uses explicit pytest markers. [Simulator cases](tests/simulator/test_integration.py#L170) and [processing setup](tests/processing/test_process_integration.py#L312) declare their inputs. The planner no longer reads fixture names or pytest call specifications. | The same 2,654 simulator and 645 processing integration IDs were collected. The exact planned set matched 390 standard acquisitions and eight column-gain variants. |
| 3 | [Saved acquisitions](tests/fixtures/optics.py#L159) combines the frozen plan with the current request and filters out cached outputs before calling the writer. | A late stage request added exactly one store after a mirror scan. The original plan, mirror file contents and modification times stayed unchanged. Reopening both stores produced identical camera pixels. |

Five isolated selections also produced exactly the expected stores. These
covered one mirror acquisition, a filtered point projection, a two-channel
time series, a processing projection and a 1.2 µm stage line-pair reconstruction
with its two 0.4 µm inputs.

Five GPU integration cases passed on fresh line-pair stores and again on
reuse. Mirror and stage used 0.5 and 10 ms. Projection used 0.5 ms.
Ruff and Git whitespace checks passed. The simulator suite, generation matrix
and hosted CI selection collected successfully.

The full matrix, processing reconstructions and multi-section mosaic were
outside the numerical run. The optical comparison and late-request check
were temporary verification runs.
