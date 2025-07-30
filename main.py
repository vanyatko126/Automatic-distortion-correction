import cv2
import numpy as np
import math
import os
from pathlib import Path

from working_on_image import image_processing, finding_chess_corners
from sorting_functions import finding_chess_horizontal_edges, finding_chess_vertical_edges, finding_rmse
from output import output_images, draw_edges, output_metrics

if __name__ == "__main__":
    path =  Path('dataset_0') / 'chess_0.jpg'   

    pattern = (17, 12)
    morph_kernel = (9, 9)
    chess_bin, chess_edges, chess, gray = image_processing(path, morph_kernel)
    output_images(chess_bin, chess_edges)
    list_coordinates, sorted_corners_x, sorted_corners_y = finding_chess_corners(chess_bin, chess_edges, (17, 12))
    vertical_edges = finding_chess_vertical_edges(sorted_corners_x, list_coordinates, (17, 12))
    horizontal_edges = finding_chess_horizontal_edges(sorted_corners_y, list_coordinates, (17, 12))
    draw_edges(vertical_edges, horizontal_edges, pattern, chess)
    vertical_mse, horizontal_mse = finding_rmse(vertical_edges, sorted_corners_x, horizontal_edges, sorted_corners_y, (17, 12))
    final_mse = (vertical_mse + horizontal_mse) / 2
    output_metrics(horizontal_mse, vertical_mse, final_mse)
# ret, corners = cv2.findChessboardCorners(chess_bin, (17, 12), None)
# cv2.drawChessboardCorners(chess, (17, 12), corners, ret)
# cv2.imwrite('0.jpg', chess)