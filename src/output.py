import cv2
from pathlib import Path

def draw_edges(vertical_edges, horizontal_edges, pattern, img, sorted_corners_x, sorted_corners_y):
    folder_path = Path("output_images")
    folder_path.mkdir(exist_ok=True)  
    vertical = pattern[1]
    horizontal = pattern[0]
    vertical_lines = img.copy()
    horizontal_lines = img.copy()
    for i in range(vertical):
        x1, y1 = sorted_corners_x[horizontal * i]
        x2, y2 = sorted_corners_x[horizontal * (i + 1) - 1]
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 7)
        for segment in vertical_edges[i]:
            for point in segment:
                cv2.circle(vertical_lines, (int(point[0]), int(point[1])), 3, (255, 0, 0), 1)
                cv2.circle(img, (int(point[0]), int(point[1])), 3, (255, 0, 0), 1)
    for i in range(horizontal):
        x1, y1 = sorted_corners_y[vertical * i]
        x2, y2 = sorted_corners_y[vertical * (i + 1) - 1]
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 7)
        for segment in horizontal_edges[i]:
            for point in segment:
                cv2.circle(horizontal_lines, (int(point[0]), int(point[1])), 3, (255, 0, 0), 1)
                cv2.circle(img, (int(point[0]), int(point[1])), 3, (255, 0, 0), 1)
    cv2.imwrite(str(folder_path / 'vertical_and_horizontal.jpg'), img)
    cv2.imwrite(str(folder_path / 'vertical.jpg'), vertical_lines)
    cv2.imwrite(str(folder_path / 'horizontal.jpg'), horizontal_lines)
    return img

def output_metrics(horizontal_mse, vertical_mse, final_mse):
    print('horizontal_mse =', horizontal_mse)
    print('vertical_mse   =', vertical_mse)
    print('final_mse      =', final_mse)

def output_images(chess_bin, chess_edges):
    folder_path = Path("output_images")
    folder_path.mkdir(exist_ok=True) 
    cv2.imwrite(str(folder_path / 'chess_bin_final.jpg'), chess_bin)
    cv2.imwrite(str(folder_path / 'chess_edges_final.jpg'), chess_edges)
    