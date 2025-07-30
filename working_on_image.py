import cv2
import numpy as np

from sorting_functions import sorting_corners_for_vertical, sorting_corners_for_horizontal


def image_processing(image_path, morph_kernel):
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel)
        img_closed = cv2.morphologyEx(bin, cv2.MORPH_CLOSE, kernel)
        img_final = cv2.morphologyEx(img_closed, cv2.MORPH_OPEN, kernel)
        sobelx = cv2.Sobel(img_final, cv2.CV_64F, 1, 0, ksize = 3)
        sobely = cv2.Sobel(img_final, cv2.CV_64F, 0, 1, ksize = 3)
        abs_sobelx = cv2.convertScaleAbs(sobelx)
        abs_sobely = cv2.convertScaleAbs(sobely)
        gradient_magnitude = cv2.addWeighted(abs_sobelx, 0.5, abs_sobely, 0.5, 0)
        _, edges = cv2.threshold(gradient_magnitude, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bin, edges, img, gray

def finding_chess_corners(image_bin, edges, pattern):
        ret, corners = cv2.findChessboardCorners(image_bin, pattern, None)
        if not ret:
            return None
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        cv2.cornerSubPix(image_bin, corners, (11, 11), (-1, -1), criteria)
        list_corners = [tuple(c) for c in corners.reshape(-1, 2)]
        sorted_corners_x = sorting_corners_for_vertical(list_corners, pattern)
        sorted_corners_y = sorting_corners_for_horizontal(list_corners, pattern)
        y, x = np.where(edges == 255)
        coordinates = np.column_stack((x, y)) 
        list_coordinates = [tuple(c) for c in coordinates]
        return list_coordinates, sorted_corners_x, sorted_corners_y