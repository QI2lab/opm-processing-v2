# Image processing

See [calibration and deskew](../../methods/deskew.md),
[deconvolution](../../methods/deconvolution.md), and
[fusion](../../methods/fusion.md) for the physical conventions around these
source-documented functions.

## Calibration

::: opm_processing.imageprocessing.camera.camera_correct

::: opm_processing.imageprocessing.camera.illumination_correct

::: opm_processing.imageprocessing.flatfield.estimate_illuminations

## Geometry and interpolation

::: opm_processing.imageprocessing.coordinates.stage_positions_to_image_coordinates

::: opm_processing.imageprocessing.opmtools.deskew_shape_estimator

::: opm_processing.imageprocessing.opmtools.orthogonal_deskew

## PSFs and RLGC

::: opm_processing.simulation.optics.point_response

::: opm_processing.simulation.optics.cartesian_point_response

::: opm_processing.imageprocessing.opmpsf.prepare_rlgc_kernel

::: opm_processing.imageprocessing.rlgc.rlgc

## Fusion

::: opm_processing.imageprocessing.tilefusion.TileFusion.match_depth_histograms

::: opm_processing.imageprocessing.tilefusion.TileFusion.run
