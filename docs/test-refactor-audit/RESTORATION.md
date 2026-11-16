# Restored test contracts

[restored-checks.csv](restored-checks.csv) maps the audit's confirmed missing,
partly covered and previously unresolved removal events to current assertions.
The historical source links and original bounds remain in
[removed-tests.csv](removed-tests.csv). A mapping records coverage in source;
executing the corresponding CPU or CUDA cases is still required for validation.

The restoration covers object recovery, missing scan planes, source fluorescence,
localization, dim backgrounds, camera noise, directional Rayleigh pairs, planar
recovery, projection/color pixels, NV12/NVENC calibration, video frame order,
ROI AO geometry, selection, traceback preservation and read/allocation bounds.
Shared workflow observers execute the real operations and check persisted pixels,
channel-PSF reuse and contiguous float32 reconstruction cores.

The reference bead/filament object is restored from the pre-`3c60e82` fixture.
It uses the current coordinate helper and retains the original subvoxel sampling.
Optical kernels come from production functions. The real writer-backed object
and planar workflows generate inverse kernels inside processing and include full
PSF margins. Original numerical bounds remain explicit in the tests.

API and reference adaptations:

- Calls to removed `rlgc_2d`, `rlgc_undersampled` and chunk-planner interfaces use
  the current `rlgc` entry point. Three-update CPU parity uses explicit initial
  state because initialization changed. SciPy supplies interpolation, convolution,
  first-minimum/peak selection and profile widths; scikit-image supplies NRMSE.
- The former point test fitted reconstruction brightness before measuring error.
  The restored check uses absolute NRMSE with the same 0.85 improvement factor,
  alongside the original absolute MSE and photon checks.
- The sparse saved-object test mixed per-voxel photon counts and density units.
  It now compares known photon sums before and after deskew with the same 10%
  bound. Source apertures and centroids come from independent truth and recorded
  geometry; no reconstruction gain or displacement is fitted.
- The shell test retains its correlation gain and strict width improvements.
  Its original analytical object is translated into a field with optical context.
  Fixed geometric support replaces output-selected support; SciPy measures widths.
- Fake planar solver/PSF results and fabricated acquisition stores are replaced
  by actual reconstruction and the existing installed acquisition-writer fixture.
  Noise checks read the calibration recorded by that fixture.
- The removed custom masked-NCC code stays removed. Its 512 MiB memory assertion
  now exercises public registration. GPU hot-pixel replacement has no current
  production API, so its former backend test is explicitly recorded as retired.

The old full/tiled mosaic comparison included a shared-state FFT layout bound.
That bound is restored at the actual convolution layout boundary with its
original tolerances. CPU fusion layout equality, tile boundaries, optical
accuracy and durable pixels have separate current owners. Direct pixel equality
between independently initialized/default-stopped scan chunks and a whole-volume
GC solve is not restored or claimed; the current scan-chunk strategy has different
initialization and random halves. This limitation remains explicit in the map.

Hosted CI includes the restored CPU owners. The qualified GPU science selection
includes the restored numerical and video families. Existing test selections are
retained. CPU and CUDA results must be reported separately; collection and lint
do not validate reconstruction quality.
