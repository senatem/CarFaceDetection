import glob

import cv2 as cv
import numpy as np

import helpers
from helpers import label, show

Y0, X0 = 200, 600
H, W = 400, 650


def locate_window(image):
    croi, _, _, _ = helpers.roi(
        image, Y0, X0, Y0 + H, X0 + W
    )  # reduce image to just where the car is likely to be
    gray = cv.cvtColor(croi, cv.COLOR_BGR2GRAY)  # grayscale
    is_day = helpers.timeofday(image)  # calculate time of day based on mean intensity
    mag = helpers.sobel(gray)  # sobel filter magnitude
    kernel = cv.getStructuringElement(
        cv.MORPH_ELLIPSE, (11, 11)
    )  # structuring element to use in morphological operations
    ws, ws_area, ws_ratio = None, 0, 0  # set initial values for window object

    for t in (
        range(60, 130, 5) if is_day else range(20, 60, 5)
    ):  # try different thresholds for best result
        closed = cv.morphologyEx(
            (mag > t).astype(np.uint8) * 255, cv.MORPH_CLOSE, kernel
        )  # close holes in found shapes
        cs, hier = cv.findContours(
            closed, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE
        )  # find contours
        for c, h in zip(cs, hier[0]):  # go through all the contours
            if h[3] == -1:  # keep holes only
                continue
            (x, y), (w, hh), r = cv.minAreaRect(
                c
            )  # find the minimum bounding rectangle (angled)
            if r < -45:  # fix height / width values for angled rectangle
                w, hh = hh, w
            a = cv.contourArea(c)

            if (
                2 < w / hh < 3.3 and w > 0.35 * W and a > ws_area and w / hh > ws_ratio
            ):  # filter via rectangularity (width/height) and size
                ws, ws_area = c, a
                ws_ratio = w / hh

    if ws is None:
        print("windshield not found")
        return

    ws = cv.convexHull(ws)  # window is convex; fills notches
    wx, wy, ww, wh = cv.boundingRect(
        ws
    )  # get the bounding rectangle for chosen shape (not angled)
    win = croi[
        wy : wy + wh, (wx + int(ww / 2)) : (wx + ww)
    ]  # crop to right half of found window

    return (
        win,
        Y0 + wy,
        X0 + wx + int(ww / 2),
        wh,
        ww,
    )  # crop, mask, offset in full image


def locate_face(win, pct=85):
    _, cr, cb = cv.split(
        cv.cvtColor(win, cv.COLOR_BGR2YCrCb).astype(np.float32)
    )  # better colorspace to look for skin
    f = cv.GaussianBlur(cr - cb, (5, 5), 0)  # skin map, lightly smoothed
    H, W = f.shape
    mask = (f > np.percentile(f, pct)).astype(
        np.uint8
    ) * 255  # threshold based on percentage
    k = cv.getStructuringElement(
        cv.MORPH_ELLIPSE, (5, 5)
    )  # kernel for morphological operations
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k)  # close the holes
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, k)  # open to remove noise
    n, _, stats, cent = cv.connectedComponentsWithStats(
        mask
    )  # separate into connected regions
    best, best_a = None, 0
    for (x, y, w, h, a), (cx, cy) in zip(stats[1:], cent[1:]):
        if (
            0.2 * H < cy < 0.6 * H and 0.6 < h / w < 2 and a > best_a
        ):  # look for largest area with the most face-like ratio
            best, best_a = (x, y, w, h), a
    return best


path = glob.glob("images/*.jpg")
for img in path:
    image = cv.imread(img)
    found = locate_window(image)

    if found is None:
        label(image, "Windshield not found", (0, 0, 255))
    else:
        window, oy, ox, wh, ww = found
        cv.rectangle(
            image, (ox, oy), (ox + int(ww / 2), oy + wh), (255, 0, 0), 2
        )  # draw window area
        face = locate_face(window)
        if face is None:
            label(image, "Face not found", (0, 165, 255))
        else:
            x, y, w, h = face
            cv.rectangle(
                image, (ox + x, oy + y), (ox + x + w, oy + y + h), (0, 255, 0), 2
            )  # draw face location
            label(image, "Face detected", (0, 255, 0))
    show(image)
