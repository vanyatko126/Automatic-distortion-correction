import cv2
import numpy as np
import os

def draw_edges(vertical_edges, horizontal_edges, pattern, img):
    folder_path = "output_images"
    vertical = pattern[1]
    horizontal = pattern[0]
    img_1 = img.copy()
    img_2 = img.copy()
    for i in range(vertical):
        for segment in vertical_edges[i]:
            for point in segment:
                cv2.circle(img_1, (int(point[0]), int(point[1])), 1, (0, 255, 0), 1)
                cv2.circle(img, (int(point[0]), int(point[1])), 1, (0, 255, 0), 1)
    for i in range(horizontal):
        for segment in horizontal_edges[i]:
            for point in segment:
                cv2.circle(img_2, (int(point[0]), int(point[1])), 1, (0, 255, 0), 1)
                cv2.circle(img, (int(point[0]), int(point[1])), 1, (0, 255, 0), 1)
    vertical_and_horizontal_path = os.path.join(folder_path, 'vertical_and_horizontal.jpg')
    cv2.imwrite(vertical_and_horizontal_path, img)
    vertical_path = os.path.join(folder_path, 'vertical.jpg')
    cv2.imwrite(vertical_path, img_1)
    horizontal_path = os.path.join(folder_path, 'horizontal.jpg')
    cv2.imwrite(horizontal_path, img_2)

    # cv2.imwrite('vertical_and_horizontal.jpg', img)
    # cv2.imwrite('vertical.jpg', img_1)
    # cv2.imwrite('horizontal.jpg', img_2)
def output_metrics(horizontal_mse, vertical_mse, final_mse):
    with open('output.txt', 'w') as file:
        print('horizontal_mse = ', horizontal_mse, file = file)
        print('vertical_mse = ', vertical_mse, file = file)
        print('final_mse = ', final_mse, file = file)
def output_images(chess_bin, chess_edges):
    folder_path = "output_images"
    chess_bin_path = os.path.join(folder_path, 'chess_bin_final.jpg')
    cv2.imwrite(chess_bin_path, chess_bin) 
    chess_edges_path = os.path.join(folder_path, 'chess_edges_final.jpg')
    cv2.imwrite(chess_edges_path, chess_edges)