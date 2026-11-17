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

The shared `physical_camera_sample` fixture also reinstates the complete specimen
matrix from the configuration immediately before `43493e4`. Its microscope,
specimen parameters, photon budgets and camera seed are identical to that
archived configuration:

| Specimen | Physical ground truth |
| --- | --- |
| Points | Two independent emitters at the recorded XYZ coordinates |
| Line pairs | Finite 100-nm cylinders at six known spacings from 0.15 to 1.2 um |
| Meridian sphere | 10-um sphere with twelve 1-um fluorescent meridian tubes |
| Siemens star | Original 100-cycle, 50-nm-thick fluorescent sheet and flat central region |

Each specimen runs with uniform and edge-taper excitation at all three archived
source/background photon budgets: `(1000, 30)`, `(100, 3)` and `(10, 0)`.
The existing physical forward model applies excitation before vectorial optical
blur, tilted camera-pixel integration, QE, Poisson detection, calibrated read
noise and unsigned ADC quantization. Original truth remains immutable. These
fixtures use the full convolution halo so fluorescence at the target boundaries
has complete optical context, including the Siemens star's square edges.

CPU numerical checks exercise all 24 camera cases, their shot/read-noise moments,
PSF margins and exact acquisition-plane selection. GPU reconstruction covers all
48 native/sparse combinations with the fine-grid PSF and independent held-out
camera draws. Gaussian-kernel analytical operator units remain separate from
this physical acquisition matrix. The restored object, photon-count,
localization and missing-plane assertions retain their existing owners.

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

The scan-memory planner removed in `65a9dc9` and its original all-channel sizing
and reuse test (R248) are restored. Automatic processing again estimates from
all channel PSFs before starting a tile, with 20% device headroom and the existing
startup allocation fallback. The planner also respects tighter CUDA pool limits;
a second test reduces the actual pool limit without fabricating allocation
errors. CUDA execution of these restored checks remains pending while the GPU
is reserved for user processing.
