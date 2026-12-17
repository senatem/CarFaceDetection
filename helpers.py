import cv2 as cv
import numpy as np


def sobel(image):
    gx = cv.Sobel(image, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(image, cv.CV_32F, 0, 1, ksize=3)
    mag = cv.blur(cv.magnitude(gx, gy), (15, 15))
    return mag


def label(
    image, text, color
):  # status text with a black outline so it's readable on any background
    cv.putText(
        image, text, (30, 60), cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 6, cv.LINE_AA
    )
    cv.putText(
        image, text, (30, 60), cv.FONT_HERSHEY_SIMPLEX, 1.5, color, 2, cv.LINE_AA
    )


def roi(image, x1, x2, y1, y2):
    roi = image[x1:x2, y1:y2]  # reduce image to given rectangle
    b, g, r = cv.split(
        roi
    )  # grayscale by just taking the blue channel, can be changed to cv2's grayscale
    return roi, b, g, r


def clahe(image):
    lab = cv.cvtColor(image, cv.COLOR_BGR2Lab)
    l, a, b = cv.split(lab)
    clahe = cv.createCLAHE()
    leq = clahe.apply(l)
    # leq = cv.medianBlur(leq, 3)
    eq = cv.merge((leq, a, b))
    return cv.cvtColor(eq, cv.COLOR_LAB2BGR)


def enhance(image, blur_value=7):
    # contrast = cv.addWeighted(image, 2.5, image, 0, 0)
    blur = cv.GaussianBlur(image, (blur_value, blur_value), 0)  # gauss blur
    # blur = cv.medianBlur(image, blur_value)
    return blur


def kmeans(
    image, k=3
):  # tried k-means over edge detection, not much better and also wasnt covered in class
    pixel_values = image.reshape((-1, 1))
    pixel_values = np.float32(pixel_values)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, (centers) = cv.kmeans(
        pixel_values, k, None, criteria, 10, cv.KMEANS_RANDOM_CENTERS
    )
    centers = np.uint8(centers)
    segmented_image = centers[labels.flatten()]
    segmented_image = segmented_image.reshape(image.shape)
    res = cv.medianBlur(segmented_image, 3)
    return res


def get_edges(image, tlow, thigh):  # canny edge detection
    canny = cv.Canny(image, tlow, thigh)
    contours, _ = cv.findContours(canny, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    return contours


def threshold(image, threshold=120):  # threshold and return region mask
    _, region = cv.threshold(image, threshold, 255, cv.THRESH_OTSU)
    return region


def timeofday(image, threshold=90):  # guess time of day based on mean intensity
    return cv.mean(image)[0] > threshold


def show(image, title=""):  # shorthand to show images
    if isinstance(image, list):
        image = np.concatenate(image, axis=1)
    cv.imshow(title, image)
    cv.waitKey()


def show_layers(image):
    x, y, _ = image.shape
    b, g, r = cv.split(image)
    lab = cv.cvtColor(image, cv.COLOR_BGR2Lab)
    l, a, bb = cv.split(lab)
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)

    height = y
    if x > 600:
        height = int((600 * y) / x)
        x = 600
    bgr = np.concatenate((b, g, r), axis=1)
    lab = np.concatenate((l, a, bb), axis=1)
    hsv = np.concatenate((h, s, v), axis=1)

    bgr = cv.resize(bgr, (height * 3, x))
    lab = cv.resize(lab, (height * 3, x))
    hsv = cv.resize(hsv, (height * 3, x))
    show(bgr)
    show(lab)
    show(hsv)


def connected(image, min_area, max_area):
    (totalLabels, labels, stats, centroid) = cv.connectedComponentsWithStats(image)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3), (1, 1))
    output = np.zeros(image.shape, dtype="uint8")
    # boxes = image.copy()
    boxes = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    for i in range(1, totalLabels):
        x = stats[i, cv.CC_STAT_LEFT]
        y = stats[i, cv.CC_STAT_TOP]
        w = stats[i, cv.CC_STAT_WIDTH]
        h = stats[i, cv.CC_STAT_HEIGHT]
        area = stats[i, cv.CC_STAT_AREA]
        (cX, cY) = centroid[i]
        if area > min_area and area < max_area:
            print("TEST")
            mask = (labels == i).astype("uint8") * 255
            mask = cv.dilate(mask, kernel, iterations=1)
            output = cv.bitwise_or(output, mask)
            boxes = cv.rectangle(boxes, (x, y), (x + w, y + h), (0, 255, 0), 5)

    return output, boxes
