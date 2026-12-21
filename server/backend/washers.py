"""Inspect the outside of one flat washer in a padded OpenCV crop."""

import cv2
import numpy as np


def _contrast(crop):
    """Estimate the light level and gradual brightness changes from the padding."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    height, width = gray.shape
    left, right = np.median(gray[:, 0]), np.median(gray[:, -1])
    top, bottom = np.median(gray[0]), np.median(gray[-1])
    background = np.linspace(left, right, width)
    slope = (bottom - top) * np.linspace(-0.5, 0.5, height)
    plane = np.clip(background + slope[:, None], 0, 255).astype(np.uint8)
    contrast = cv2.absdiff(gray, plane)
    border = np.concatenate((contrast[0], contrast[-1], contrast[:, 0], contrast[:, -1]))
    noise = np.percentile(border, 90)
    otsu, _ = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    floor = max(4, noise + 2)
    return contrast, max(8, floor, 0.7 * otsu), floor


def _silhouette(contrast, cutoff):
    """Separate the washer from the background using a contrast threshold."""
    _, mask = cv2.threshold(contrast, cutoff, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    outer = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(outer)
    height, width = contrast.shape
    if x == 0 or y == 0 or x + w == width or y + h == height:
        return None  # The crop may have cut off the rim.
    if min(w, h) < 32 or cv2.contourArea(outer) < contrast.size * 0.08:
        return None

    # Filling only the outside contour removes the bore and enclosed highlights.
    filled = np.zeros_like(contrast)
    cv2.drawContours(filled, [outer], -1, 255, cv2.FILLED)
    return outer, filled


def _rim_profile(outer, filled):
    """Return 360 measured radii, with the expected ellipse radius set to 1."""
    # The convex hull bridges most bites so they don't pull the fit inward.
    hull = cv2.convexHull(outer)
    if len(hull) < 8:
        return None
    (cx, cy), (short, long), angle = cv2.fitEllipse(hull)
    if short < 30 or short < 0.60 * long:
        return None

    # Rotate each ray with the ellipse so a slightly tilted washer still fits.
    theta = np.deg2rad(np.arange(360))
    a = np.deg2rad(angle)
    u = short / 2 * np.cos(theta)
    v = long / 2 * np.sin(theta)
    dx = u * np.cos(a) - v * np.sin(a)
    dy = u * np.sin(a) + v * np.cos(a)
    radius = np.linspace(0, 1.15, 231)[:, None]
    x = np.rint(cx + radius * dx).astype(int)
    y = np.rint(cy + radius * dy).astype(int)
    height, width = filled.shape
    samples = filled[y.clip(0, height - 1), x.clip(0, width - 1)]
    profile = np.max(np.where(samples > 0, radius, 0), axis=0)
    if np.mean(np.abs(profile - 1) <= 0.06) < 0.70:
        return None  # Too little of the outline agrees with one ellipse.
    return profile


def check_washer(crop):
    """Return condition and sustained rim depth as a percentage of local radius.

    Supply a padded uint8 BGR crop of one washer. Higher scores mean deeper
    missing sections. A score of None means the rim could not be measured.
    """
    unknown = {"condition": "uncertain", "score": None}
    if (not isinstance(crop, np.ndarray) or crop.dtype != np.uint8
            or crop.ndim != 3 or crop.shape[2] != 3 or min(crop.shape[:2]) < 34):
        return unknown
    if max(crop.shape[:2]) > 640:
        scale = 640 / max(crop.shape[:2])
        if min(crop.shape[:2]) * scale < 34:
            return unknown
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    contrast, cutoff, floor = _contrast(crop)
    if np.percentile(contrast, 98) < 12:
        return unknown
    # Retry with a lower cutoff if reflections split the washer into fragments.
    for threshold in (cutoff, floor):
        result = _silhouette(contrast, threshold)
        if result is not None:
            profile = _rim_profile(*result)
            if profile is not None:
                break
    else:
        return unknown

    # Require a dip across several neighbouring angles, including across 0°.
    windows = np.stack([np.roll(profile, i) for i in range(-4, 5)])
    depth = 1 - np.min(np.median(windows, axis=0))
    score = round(100 * max(0.0, float(depth)), 1)
    if score >= 10:
        condition = "damaged"
    elif score <= 6:
        condition = "intact"
    else:
        condition = "uncertain"
    return {"condition": condition, "score": score}
