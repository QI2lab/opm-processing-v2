"""Specimen coordinates in µm, relative to the same ROI center.

The scan translates along Cartesian Y. A tilted detector row makes an angle
theta with Y in the YZ plane. X is common to both coordinate systems.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

from opm_processing.simulation.backend import xp

Coordinate = float | xp.ndarray


@cache
def _tilt(theta_rad: float) -> tuple[float, float, float]:
    """Transform unit row and depth vectors with opm-v2, leaving arrays on xp."""
    from opm_v2.utils.position_tools import cam2lab, lab2cam

    angle = float(xp.rad2deg(theta_rad))
    _, dy, dz = cam2lab(0, 1, 0, angle)
    _, dr, _ = lab2cam(0, 0, 1, angle)
    return float(dy), float(dz), float(dr)


class CartesianZYX(NamedTuple):
    """Depth, lateral position along the scan direction, and column."""

    z: Coordinate
    y: Coordinate
    x: Coordinate

    def to_oblique(self, theta_rad: float) -> ObliqueSRX:
        """Return the scan and row at which each point crosses the tilted plane."""
        dy, dz, dr = _tilt(float(theta_rad))
        # Project onto the sheet normal before scaling to preserve zero crossings.
        scan = (self.y * dz - self.z * dy) * dr
        return ObliqueSRX(scan, self.z * dr, self.x)


class ObliqueSRX(NamedTuple):
    """Scan position, distance along the tilted detector row, and column."""

    s: Coordinate
    r: Coordinate
    x: Coordinate

    def to_cartesian(self, theta_rad: float) -> CartesianZYX:
        """Return the Cartesian position sampled by each oblique coordinate."""
        dy, dz, _ = _tilt(float(theta_rad))
        return CartesianZYX(self.r * dz, self.s + self.r * dy, self.x)
