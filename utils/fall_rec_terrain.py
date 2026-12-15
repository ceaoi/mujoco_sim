"""Fixed, standalone MJCF terrains for fall-recovery deployment (difficulty 0.5)."""

import xml.etree.ElementTree as ET

import numpy as np


class FallRecoveryTerrain:
    names = ("flat", "stairs", "boxes", "slope")
    centers = np.array(((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)))
    size = 8.0
    outside_height = -1.0
    step_height = 0.15
    step_width = 0.24
    stairs_border = 1.0
    stairs_platform = 3.0
    grid_width = 0.45
    grid_height = 0.175
    slope = 0.275
    slope_border = 0.25
    horizontal_scale = 0.1
    vertical_scale = 0.005

    def __init__(self, seed=42):
        self.asset = ET.Element("asset")
        self.worldbody = ET.Element("worldbody")
        # Each row is xmin, ymin, xmax, ymax, top. Used for conservative spawn clearance.
        self.boxes = []
        ET.SubElement(
            self.worldbody,
            "geom",
            name="outside_ground",
            type="plane",
            pos=f"0 0 {self.outside_height}",
            size="0 0 .1",
            rgba=".22 .24 .25 1",
        )
        self._box(0, (0, 0), (8, 8), 0.0)
        self._stairs()
        self._grid(np.random.default_rng(seed))
        self._slope()
        self.boxes = np.asarray(self.boxes)

    def _box(self, index, offset, size, top):
        xy = self.centers[index] + offset
        half = np.asarray(size) / 2
        bottom = self.outside_height - 0.1
        color = (".45 .5 .45 1", ".6 .5 .4 1", ".4 .5 .6 1", ".5 .6 .4 1")[index]
        ET.SubElement(
            self.worldbody,
            "geom",
            name=f"terrain_box_{len(self.boxes)}",
            type="box",
            pos=" ".join(map(str, (*xy, (top + bottom) / 2))),
            size=" ".join(map(str, (*half, (top - bottom) / 2))),
            rgba=color,
        )
        self.boxes.append((*(xy - half), *(xy + half), top))

    def _stairs(self):
        self._box(1, (0, 0), (8, 8), 0.0)
        inner = self.size - 2 * self.stairs_border
        count = int((inner - self.stairs_platform) // (2 * self.step_width) + 1)
        # Nested static solids have the same exposed surfaces as the reference stair rings.
        for level in range(count + 1):
            width = inner - 2 * level * self.step_width
            self._box(1, (0, 0), (width, width), (level + 1) * self.step_height)

    def _grid(self, rng):
        count = int(self.size / self.grid_width)
        inner = count * self.grid_width
        border = (self.size - inner) / 2
        for sign in (-1, 1):
            self._box(2, (sign * (4 - border / 2), 0), (border, 8), 0.0)
            self._box(2, (0, sign * (4 - border / 2)), (inner, border), 0.0)
        # Split cells at the platform edges so it is exactly 2 x 2 m, including negative cells.
        edges = np.unique(np.r_[np.linspace(-inner / 2, inner / 2, count + 1), -1.0, 1.0])
        heights = rng.uniform(-self.grid_height, self.grid_height, (count, count))
        for x0, x1 in zip(edges[:-1], edges[1:], strict=True):
            for y0, y1 in zip(edges[:-1], edges[1:], strict=True):
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                ix, iy = np.floor((np.array((x, y)) + inner / 2) / self.grid_width).astype(int)
                top = 0.0 if abs(x) < 1 and abs(y) < 1 else heights[ix, iy]
                self._box(2, (x, y), (x1 - x0, y1 - y0), top)

    def _slope(self):
        self.slope_axis = np.linspace(-4, 4, round(self.size / self.horizontal_scale) + 1)
        half = self.size / 2 - self.slope_border
        profile = np.maximum(0.0, (half - np.abs(self.slope_axis)) / half)
        height_max = int(self.slope * half / self.vertical_scale)
        heights = height_max * np.outer(profile, profile)
        platform_height = height_max * ((half - 1.0) / half) ** 2
        self.slope_heights = np.rint(np.minimum(heights, platform_height)) * self.vertical_scale
        peak = self.slope_heights.max()
        ET.SubElement(
            self.asset,
            "hfield",
            name="fall_rec_slope",
            nrow=str(len(profile)),
            ncol=str(len(profile)),
            size=f"4 4 {peak} .1",
            elevation=" ".join(map(str, (self.slope_heights / peak).ravel())),
        )
        ET.SubElement(
            self.worldbody,
            "geom",
            name="terrain_slope",
            type="hfield",
            hfield="fall_rec_slope",
            pos="0 10 0",
            rgba=".5 .6 .4 1",
        )

    def region_index(self, xy):
        inside = np.all(np.abs(np.asarray(xy) - self.centers) <= self.size / 2, axis=1)
        indices = np.flatnonzero(inside)
        return int(indices[0]) if indices.size else -1

    def max_height(self, lower, upper):
        """Highest surface over an xy rectangle, conservatively including hfield cell vertices."""
        lower, upper = np.asarray(lower), np.asarray(upper)
        overlaps = np.all(self.boxes[:, :2] <= upper, axis=1) & np.all(self.boxes[:, 2:4] >= lower, axis=1)
        highest = max(self.outside_height, self.boxes[overlaps, 4].max(initial=self.outside_height))
        local_lower, local_upper = lower - self.centers[3], upper - self.centers[3]
        if np.all(local_lower <= 4) and np.all(local_upper >= -4):
            start = np.clip(np.searchsorted(self.slope_axis, local_lower) - 1, 0, len(self.slope_axis) - 1)
            end = np.clip(np.searchsorted(self.slope_axis, local_upper) + 1, 1, len(self.slope_axis))
            highest = max(highest, self.slope_heights[start[0] : end[0], start[1] : end[1]].max())
        return float(highest)
