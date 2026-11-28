"""Measure a ship in its radar cut-out: length and bearing.

The ship is the bright blob in the middle of the cut-out (pixels 15 dB above
the sea around it).

Bearing is the direction of the blob's long axis, from 0 to 180 degrees
clockwise from north. The radar cannot tell bow from stern for sure, so the
ship points either along the bearing or the opposite way (bearing + 180).

Heading (0 to 360) is the more likely of those two. On most ships the bridge
and engine room are at the stern and give the strongest echo, so the ship is
taken to move away from the bright end of its blob. Checked against the AIS
course of 358 moving ships, that picks the right end 2 times in 3 (3 in 4 for
tankers, close to a coin flip for passenger ships). Treat it as a weight, not
a fact: HEADING_CHANCE of it being right, the rest for the opposite way.

Length combines two estimates: the CNN's own, which runs short, and the length
of the blob along its axis with the radar blur taken out. The two weights were
fitted against the AIS length of 510 ships seen on 15 to 19 Nov 2024. For a
boat the CNN puts under 30 m, the CNN's estimate is kept: the blur is as big
as the boat, so the blob says nothing about its length.

How good it is, checked against AIS on those ships:
  length   over 80 m: half of the ships are within 12 %; 30 to 80 m: within 18 %;
           under 30 m: within 15 %
  bearing  over 150 m: within 20 degrees for 96 % of ships; 80 to 150 m: 80 %;
           under 80 m: 58 %
Width cannot be measured: a pixel is 10 m and the blur about 20 m, which is as
wide as most ships.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

BLUR_M = 35.0                    # how much the radar blur adds to a blob's length
CNN_WEIGHT, BLOB_WEIGHT = 0.78, 0.40   # fitted against AIS lengths
HEADING_CHANCE = 0.67            # how often the heading picks the right end of the ship


# Length (m), bearing (0 to 180 degrees from north) and heading (0 to 360) of
# the ship in a cut-out. vv and vh are the two radar bands in dB, with the ship
# in the middle. If no blob is found, the CNN length is returned as it is and
# bearing and heading are NaN.
def measure(vv: np.ndarray, vh: np.ndarray, cnn_length_m: float, res: float = 10.0) -> tuple:
    ok = vv > -1000
    if ok.sum() < 50:
        return cnn_length_m, np.nan, np.nan
    bright = ok & ((vv > np.median(vv[ok]) + 15) | (vh > np.median(vh[ok]) + 15))
    blobs, n = ndimage.label(bright, structure=np.ones((3, 3)))
    if n == 0:
        return cnn_length_m, np.nan, np.nan
    rows, cols = np.nonzero(blobs)
    mid = vv.shape[0] // 2
    nearest = blobs[rows, cols][np.argmin((rows - mid) ** 2 + (cols - mid) ** 2)]  # the blob closest to the middle
    rows, cols = np.nonzero(blobs == nearest)
    if len(rows) < 3:
        return cnn_length_m, np.nan, np.nan

    # the long axis of the blob, each pixel weighted by its brightness (used for the length)
    w = 10 ** (vv[rows, cols] / 10)
    east, north = cols - np.average(cols, weights=w), -(rows - np.average(rows, weights=w))
    _, axes = np.linalg.eigh(np.cov(np.vstack([east, north]), aweights=w))
    along = east * axes[0, 1] + north * axes[1, 1]

    # Bearing and heading come from the core of the ship only: the pixels within
    # 14 dB of its brightest one. The fainter rim is radar smear, which runs along
    # the satellite's flight path and would pass for a north-south hull. A core
    # that is not clearly longer than wide gives no bearing at all.
    bearing = heading = np.nan
    top = np.argmax(vv[rows, cols])
    cores, _ = ndimage.label(ok & (vv >= vv[rows[top], cols[top]] - 14), structure=np.ones((3, 3)))
    r2, c2 = np.nonzero(cores == cores[rows[top], cols[top]])
    if len(r2) >= 3:
        w2 = 10 ** (vv[r2, c2] / 10)
        e2, n2 = c2 - np.average(c2, weights=w2), -(r2 - np.average(r2, weights=w2))
        spread, ax2 = np.linalg.eigh(np.cov(np.vstack([e2, n2]), aweights=w2))
        if np.sqrt(spread[1] / max(spread[0], 1e-3)) >= 1.5:
            bearing = np.degrees(np.arctan2(ax2[0, 1], ax2[1, 1])) % 180
            # positions are measured from the brightest part, so the rest of the hull lies
            # on the side where they are mostly positive: the ship points that way
            way = 1.0 if (e2 * ax2[0, 1] + n2 * ax2[1, 1]).mean() >= 0 else -1.0
            heading = np.degrees(np.arctan2(way * ax2[0, 1], way * ax2[1, 1])) % 360

    if cnn_length_m < 30:  # a small boat: keep the CNN's length
        return cnn_length_m, bearing, heading
    # a bar of length L has a spread of L / sqrt(12); then take the blur out
    blob_m = np.sqrt(12 * np.average(along ** 2, weights=w)) * res
    blob_m = np.sqrt(max(blob_m ** 2 - BLUR_M ** 2, 15.0 ** 2))
    blob_m = min(blob_m, 2 * cnn_length_m)  # a blob merged with a neighbour must not blow the length up
    return CNN_WEIGHT * cnn_length_m + BLOB_WEIGHT * blob_m, bearing, heading
