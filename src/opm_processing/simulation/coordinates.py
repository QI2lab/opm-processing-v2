"""Specimen coordinates in µm, relative to the same ROI center.

The scan translates along Cartesian Y. A tilted detector row makes an angle
theta with Y in the YZ plane. X is common to both coordinate systems.
"""

from __future__ import annotations

from typing import NamedTuple

from opm_processing.simulation.backend import xp

Coordinate = float | xp.ndarray


class CartesianZYX(NamedTuple):
    """Depth, lateral position along the scan direction, and column."""

    z: Coordinate
    y: Coordinate
    x: Coordinate

    def to_oblique(self, theta_rad: float) -> ObliqueSRX:
        """Return the scan and row at which each point crosses the tilted plane."""
        s = self.y - self.z / xp.tan(theta_rad)
        r = self.z / xp.sin(theta_rad)
        return ObliqueSRX(s, r, self.x)


class ObliqueSRX(NamedTuple):
    """Scan position, distance along the tilted detector row, and column."""

    s: Coordinate
    r: Coordinate
    x: Coordinate

    def to_cartesian(self, theta_rad: float) -> CartesianZYX:
        """Return the Cartesian position sampled by each oblique coordinate."""
        z = self.r * xp.sin(theta_rad)
        y = self.s + self.r * xp.cos(theta_rad)
        return CartesianZYX(z, y, self.x)
