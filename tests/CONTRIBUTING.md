# Test conventions

Only unit and integration tests are permitted. Classify every test with exactly
one of those markers. Put simulator tests in `tests/simulator` and processing
tests in `tests/processing`. Collection supplies the hardware marker.
Do not add smoke, API, regression, snapshot, benchmark or
argument-forwarding tests. Cover core numerical processing, scientific accuracy,
the acquisition/storage lifecycle, numerical projections, video encoding and ROI
geometry. Check actual pixels, physical scales and output fidelity.
Unit tests may use other modules to prepare inputs. Assert behavior in one
module only. Check interactions between modules in integration tests.
Coordinate-repair utilities, legacy adapters and PTV are outside this suite.
Depth histogram matching during fusion is temporarily exempt from testing.

Use shared fixtures in `tests/fixtures` for data, acquisition settings, storage
and cleanup. Reuse those fixtures and parameterize settings rather
than adding parallel workflow builders. Keep mutable data function-scoped and
cache expensive immutable optics and fixed camera realizations, keyed by their
complete physical settings.
Call production functions directly; do not add small pass-through helpers,
single-use wrappers or generalized test frameworks. Keep tests and NumPy-style
docstrings concise. Do not import helpers from test modules or `conftest.py`.
Keep workflow tests focused on their interaction: durable pixels, coordinates,
selection, resume and storage. Put detailed numerical acceptance in the shared
core processing cases. Do not replay the processing pipeline or rebuild
camera-space envelopes in every workflow to check the same operation again.
Give each behavior one primary test or parameterized family. Integrations own
interactions between components, not another numerical parameter sweep. After
an output passes its scientific check, exact pixel preservation against unchanged
truth does not require repeating that calculation. Keep independent coordinate
and checkpoint assertions. See the test guide for coverage.

Unit tests use known analytical objects, independently blurred scenes or explicitly
prescribed metadata and decision states. Use actual library operators and installed
packages, not copies of processing algorithms. Analytical geometry, camera
probabilities and physical truth belong in the shared simulation/measurement code.
Check those independent references against analytical results or installed
operators before relying on them for accuracy assertions.

Every integration must execute the complete chain:

1. Construct a known fluorescent object in physical coordinates.
2. Apply the moving sheet before emission blur. In the camera stage, sum the
   overlapping rates per sensor pixel and multiply by exposure. Draw Poisson
   counts once per pixel before read noise, gain, offset and unsigned ADC digitization.
3. Write camera frames through the installed opm-v2 `OpmDataHandler` lifecycle
   and its real ome-writers TensorStore backend.
4. Read the written metadata and run actual processing functions or registered
   commands with their real parsers. Deconvolution must generate its production
   optical kernels inside processing; other paths do not generate unused inverse
   kernels merely for test setup.
5. Reopen final storage and assert pixels, coordinates, completion and accuracy
   against the original simulated truth.

Hand-built acquisition lookalikes, injected processing calibration attributes,
cached solver outputs and measured-PSF options cannot replace integration stages.
Measured-PSF loading, explicit optical-parameter calibration, metadata-only
operations, GUI selection and format serialization belong in units. Missing
producer dependencies are errors. Calibrated-input workflows may read detector
fields saved with the production writer from the simulated detector response.

Use actual yaozarrs/TensorStore writers and readers. Native I/O needs pytest
temporary directories; reuse filesystem mocks only where Python can intercept
the operations. Zarr-python is allowed for attribute edits and napari viewing,
not pixel processing/storage. Do not invent arrays, futures, codecs, optimizers
or package results. Observers execute the real operation. Mock only necessary
filesystem/UI interaction and inject faults only in error-handling tests.

Scientific assertions must not fit reconstruction gain or shifts, select regions
from reconstructed intensities, substitute production output for truth, or relax
accuracy to match a failure. Geometry and photon-volume checks use the supported
30-degree convention.

Core processing integrations check raw inputs, generated PSFs, haloed sequential
scan chunks, deskew, registration, fusion and reopened outputs. Check bounded chunk
state and partial last tiles where those behaviors are under test. Sources must
cross multiple real tile borders with foreground on both sides. Comparing two
processing layouts alone is not scientific accuracy. Scan chunks have their own
initialization and random halves; default tiled RLGC continues them to the latest
first-local-KL accepted iteration without replay. Use real allocation failures
to test fallback. Do not fabricate out-of-memory exceptions.

Require foreground across multiple observed tile borders and verify
actual Ryomen execution, shifted final deskew crops and callback continuation
without replay. Check dark-noise variance in known optical vacuum, excluding
spatially varying fluorescent background. Noisy deskew samples use bounds from
the original local camera samples.

Build fluorescent targets in `opm_processing.simulation.lab_scene` on the 50 nm
Cartesian grid. Keep the scene independent of scan sampling. Derive scientific
checks and tolerances from the generated coordinates, optics, sampling and
detector calibration. For point sources, compare the full sampled photon
distribution with the illuminated PSFs of the generated emitters. Attribute
overlapping signal in proportion to each emitter's predicted photon rate.
Render optics in `opm_processing.simulation.optics` in
`(scan, tilted row, X)` order over the physical 1900 × 256 sensor field.
Cover the specimen and PSF at 0.4, 0.8 and 1.2 µm scan steps. Preserve the
sensor coordinates and acquisition direction across scan steps. Analytical
operator and probability references may use the small arrays their equations
require. Physical accuracy apertures need PSF margins in the actual observed
camera or ROI, with no exception to accommodate an undersized fixture.

Extend existing acquisition workflows for interruption/resume, moves and copies,
separate raw/output directories, cached registration, numerical projections and
ROI/TIFF export. Preserve metadata and journals; assert current paths, pixels,
physical units and completion. Keep filesystem and execution assertions local to
the workflow that exercises them instead of installing global observers.

Install the real producer without microscope-control dependencies:

```bash
uv sync --group dev
uv pip install --no-deps "opm-v2 @ git+https://github.com/QI2lab/opm-v2@c36b5209899ab9e097c1f24229358d2f3445e165"
```

Update producer and writer pins together. Hosted CI runs the CPU selection in
`tests/ci.txt` on Ubuntu and Windows. Manual Science validation runs
`tests/processing/test_camera_correction.py`. The manual workflow provides `cpu-science`,
`gpu-science`, `full-cpu`, and `full-gpu` profiles.
Supply the JSON label or labels of an existing runner with qualified RAM and
scratch capacity; standard hosted capacity has not been validated for science
profiles. GPU profiles require CuPy and a visible CUDA device. They install
the current checkout editable without replacing CUDA libraries.
Numerical and allocation errors remain failures.
Science profiles serialize to
avoid sharing a GPU concurrently.
Both workflows retain JUnit and coverage XML as run artifacts, including failures.
Relevant CUDA changes require a real GPU validation result before merge.
Report CPU/CUDA results separately and honor session restrictions on reruns.
Do not hide numerical failures with skip/xfail. Runtime/memory measurements and local
investigation reports belong in ignored `diagnostics/` or `.tmp/`, outside
pytest and published documentation.
