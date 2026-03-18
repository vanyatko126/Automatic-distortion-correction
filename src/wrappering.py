from pathlib import Path
import cv2

from working_on_image import image_processing, finding_chess_corners
from sorting_functions import finding_chess_horizontal_edges, finding_chess_vertical_edges, counting_rmse
from output import output_images, draw_edges

def Wrapper(path_to_image, chess_pattern_size):
    # path_to_image = Path(path_to_image)
    morph_kernel = (15, 15)
    chess_bin, chess_edges, chess, gray = image_processing(path_to_image, morph_kernel)
    output_images(chess_bin, chess_edges)
    list_coordinates, sorted_corners_x, sorted_corners_y = finding_chess_corners(chess_bin, chess_edges, chess_pattern_size)
    vertical_edges = finding_chess_vertical_edges(sorted_corners_x, list_coordinates, chess_pattern_size)
    horizontal_edges = finding_chess_horizontal_edges(sorted_corners_y, list_coordinates, chess_pattern_size)
    draw_edges(vertical_edges, horizontal_edges, chess_pattern_size, chess,sorted_corners_x, sorted_corners_y)
    final_mse = counting_rmse(vertical_edges, sorted_corners_x, horizontal_edges, sorted_corners_y, chess_pattern_size)
    print(final_mse)
    # for i in range(1):
        # cv2.circle(chess, (int(sorted_corners_x[i][0]), int(sorted_corners_x[i][1])), 3, (0, 0, 255), 3)
    # cv2.imwrite('lol.jpg', chess)
    # output_metrics(horizontal_mse, vertical_mse, final_mse)
