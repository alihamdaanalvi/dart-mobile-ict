"""Look for visible breaks in separated bolts and nuts on a plain background."""
import cv2
import numpy as np


def narrow_notch(contour, size):
    # Walk a short distance on both sides of each outline point. At a crack
    # the two arms face each other. The normal step at a bolt head is wider.
    points = contour.reshape(-1,2).astype(float)
    if cv2.contourArea(contour, oriented=True) > 0:
        points = points[::-1]
    for fraction in (0.06, 0.09, 0.13, 0.18):
        step = max(6, round(size * fraction))
        a = np.roll(points, step, axis=0) - points
        b = np.roll(points, -step, axis=0) - points
        inward = a[:, 1]*b[:, 0] - a[:, 0]*b[:, 1]
        dot = (a*b).sum(axis=1)
        lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        if np.any((inward > 0) & (dot > 0.32*lengths) & (lengths > 0.54*step**2)):
            return True
    return False


def check_edge(crop, label):
    unknown = dict(condition="uncertain", finding="Unclear outline")
    if min(crop.shape[:2]) < 30:
        return unknown
    if max(crop.shape[:2]) > 500:
        scale = 500 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Use all colour channels so that pale blue metal stays in the mask.
    border = np.vstack((crop[0], crop[-1], crop[:,0], crop[:,-1]))
    background = np.median(border, axis=0)
    contrast = np.max(np.abs(crop.astype(float)-background),axis=2)
    mask = (contrast > 7).astype("uint8")
    # Join tiny gaps between highlights before measuring the outline.
    radius = max(1, round(max(mask.shape)*0.011))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    if label=="nut":
        # Bright faces can look white except for a thin, dotted outside line.
        mask = cv2.dilate(mask, np.ones((9,9),np.uint8))
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    else:
        mask = cv2.medianBlur(mask,3)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return unknown
    parts = sorted(contours, key=cv2.contourArea, reverse=True)
    outer = parts[0]
    x,y,w,h = cv2.boundingRect(outer)
    size = max(w,h)
    area = cv2.contourArea(outer)
    if size < 30 or area < 0.04*mask.size or min(x,y,mask.shape[1]-x-w,mask.shape[0]-y-h)<1:
        return unknown

    # A second substantial piece just across a gap can be a separated end.
    if len(parts)>1 and cv2.contourArea(parts[1]) > 0.07*area:
        field = np.ones_like(mask)
        cv2.drawContours(field,[outer],-1,0,cv2.FILLED)
        distance = cv2.distanceTransform(field,cv2.DIST_L2,5)
        gap = distance[tuple(parts[1].reshape(-1,2).T[::-1])].min()
        if 2 < gap < 0.17*size:
            return dict(condition="damaged", finding="Separated pieces")

    if label == "bolt":
        if narrow_notch(outer,size):
            return dict(condition="damaged",finding="Bolt notch")
    else:
        # A nut has straight faces and corners. Its central hole is ignored.
        hull = cv2.convexHull(outer,returnPoints=False)
        try:
            dips = cv2.convexityDefects(outer,hull)
        except cv2.error:
            return unknown  # A self-intersecting outline cannot be measured.
        if dips is not None and dips.reshape(-1,4)[:,3].max()/256 > 0.10*size:
            return dict(condition="damaged",finding="Nut edge gap")
    return dict(condition="intact",finding="No visible break")
