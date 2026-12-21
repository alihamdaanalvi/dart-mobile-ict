"""Restore the scale of a small regular tray when it came from a screenshot."""
import cv2
import numpy as np


def tile_edges(occupied):
    length = len(occupied)
    edges = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
    spans = [(a,b) for a,b in edges.reshape(-1,2) if b-a >= length*0.02]
    if not 5 <= len(spans) <= 20:
        return [0, length]
    centers = np.array([(a+b)/2 for a,b in spans])
    steps = np.diff(centers)
    if steps.std() > 0.18*steps.mean():
        return [0, length]
    cuts = [(spans[i-1][1]+spans[i][0])//2 for i in range(2,len(spans)-1,2)]
    return [0,*cuts,length]


def grid_edges(image):
    mask = image.min(axis=2) < 235
    return tile_edges(mask.any(axis=0)), tile_edges(mask.any(axis=1))


def prepare_tray(image):
    # Only trim a light rectangle when its contents form repeated rows AND
    # columns. Leave irregular photos, blank frames and ordinary trays alone.
    h,w = image.shape[:2]
    if min(h,w) < 180:
        return image
    xs,ys = grid_edges(image)
    candidate = image
    if min(len(xs),len(ys)) <= 2:
        white = cv2.inRange(image, (239,239,239), (255,255,255))
        contours,_ = cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image
        outer = max(contours,key=cv2.contourArea)
        x,y,cw,ch = cv2.boundingRect(outer)
        if cw*ch < 0.18*w*h or cv2.contourArea(outer) < 0.95*cw*ch:
            return image
        candidate = image[y:y+ch,x:x+cw]
        xs,ys = grid_edges(candidate)
        if min(len(xs),len(ys)) <= 2:
            return image
    h,w = candidate.shape[:2]
    if min(h,w) < 900 and max(h,w) < 1800:
        scale = 1800/max(h,w)
        candidate = cv2.resize(candidate, (round(w*scale),round(h*scale)),
                               interpolation=cv2.INTER_CUBIC)
    return candidate


def find_parts(image, predict):
    """Detect in tiles on regular grids, returning full-image coordinates."""
    if min(image.shape[:2]) >= 900:
        xs,ys = grid_edges(image)
        if min(len(xs),len(ys)) > 2:
            found = []
            for y,bottom in zip(ys,ys[1:]):
                for x,right in zip(xs,xs[1:]):
                    for part in predict(image[y:bottom,x:right]):
                        l,t,r,b = part["box"]
                        part["box"] = [l+int(x),t+int(y),r+int(x),b+int(y)]
                        found.append(part)
            return found
    return predict(image)
