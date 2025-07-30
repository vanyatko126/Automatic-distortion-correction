import cv2
import numpy as np
import math

def sorting_corners_for_vertical(current_corners, pattern):
    number_of_vertical_edges = pattern[1] # 12
    number_of_horizontal_edges = pattern[0] # 17
    grouped_corners = [current_corners[i:i + number_of_horizontal_edges] for i in range(0, number_of_horizontal_edges * number_of_vertical_edges, number_of_horizontal_edges)]
    reordered_groups = grouped_corners[::-1]
    final_corners = [point for group in reordered_groups for point in group]
    return final_corners

def sorting_corners_for_horizontal(current_corners, pattern):
    number_of_vertical_edges = pattern[1] # 12
    number_of_horizontal_edges = pattern[0] # 17
    verticals = [current_corners[i:i + number_of_horizontal_edges] for i in range(0, number_of_vertical_edges * number_of_horizontal_edges, number_of_horizontal_edges)]
    verticals = verticals[::-1] 
    horizontals = []
    for i in range(number_of_horizontal_edges): 
        horizontal = [vertical[i] for vertical in verticals] 
        horizontals.append(horizontal)
    final_corners = [point for horizontal in horizontals for point in horizontal]
    return final_corners

def distination_between_corners_y(sorted_corners_y, pattern):
    number_of_vertical_edges = pattern[1] # 12
    number_of_horizontal_edges = pattern[0] # 17
    array = []
    for i in range(number_of_horizontal_edges - 1):
        for j in range(number_of_vertical_edges):
            delta = sorted_corners_y[j + number_of_vertical_edges * (i + 1)][1] - sorted_corners_y[j + i * number_of_vertical_edges][1]
            array.append(abs(delta))
    return array

def distination_between_corners_x(sorted_corners_x, pattern):
    number_of_vertical_edges = pattern[1] # 12
    number_of_horizontal_edges = pattern[0] # 17    
    array = []
    for i in range(number_of_vertical_edges - 1):
        for j in range(number_of_horizontal_edges):
            delta = sorted_corners_x[j + number_of_horizontal_edges * (i + 1)][0] - sorted_corners_x[j + i * number_of_horizontal_edges][0]
            array.append(abs(delta))
    return array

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

def finding_chess_vertical_edges(sorted_corners_x, list_coordinates, pattern):
    number_of_vertical_edges = pattern[1]
    number_of_horizontal_edges = pattern[0]
    output = []
    
    for i in range(number_of_vertical_edges):
        start_idx = number_of_horizontal_edges * i
        end_idx = number_of_horizontal_edges * (i + 1)
        x_corners = [corner[0] for corner in sorted_corners_x[start_idx : end_idx]]
        y_corners = [corner[1] for corner in sorted_corners_x[start_idx : end_idx]]
        coords = np.array(list_coordinates)
        sorted_indices = np.argsort(coords[:, 0])
        sorted_coords = coords[sorted_indices]
        delta = np.max(distination_between_corners_x(sorted_corners_x, pattern)) / 4
        alpha = 15
        
        vertical_output = []
        for j in range(number_of_horizontal_edges - 1):
            med_x = (x_corners[j] + x_corners[j + 1]) / 2
            y_min = min(y_corners[j], y_corners[j + 1])
            y_max = max(y_corners[j], y_corners[j + 1])
            mask = (np.abs(sorted_coords[:, 0] - med_x) <= delta) & (sorted_coords[:, 1] >= y_min) & (sorted_coords[:, 1] <= y_max)
            vertical_points = sorted_coords[mask]
            vertical_points_list = [tuple(c) for c in vertical_points]
            corrected_points = [p for p in vertical_points_list if all(abs(p[1] - y) > alpha for y in [y_corners[j], y_corners[j + 1]])]
            vertical_output.append(tuple(set(corrected_points)))
        
        output.append(vertical_output)
    
    output_d_array = np.array(output, dtype=object)
    
    return output_d_array

def finding_chess_horizontal_edges(sorted_corners_y, list_coordinates, pattern):
    number_of_vertical_edges = pattern[1]
    number_of_horizontal_edges = pattern[0]
    output = []
    
    for i in range(number_of_horizontal_edges):
        start_idx = number_of_vertical_edges * i
        end_idx = number_of_vertical_edges * (i + 1)
        y_corners = [corner[1] for corner in sorted_corners_y[start_idx : end_idx]]
        x_corners = [corner[0] for corner in sorted_corners_y[start_idx : end_idx]]
        coords = np.array(list_coordinates)
        sorted_indices = np.argsort(coords[:, 1])
        sorted_coords = coords[sorted_indices]
        delta = np.max(distination_between_corners_y(sorted_corners_y, pattern)) / 3
        alpha = 15
        
        horizontal_output = []
        for j in range(number_of_vertical_edges - 1):
            med_y = (y_corners[j] + y_corners[j + 1]) / 2
            x_min = min(x_corners[j], x_corners[j + 1])
            x_max = max(x_corners[j], x_corners[j + 1])
            mask = (np.abs(sorted_coords[:, 1] - med_y) <= delta) & (sorted_coords[:, 0] >= x_min) & (sorted_coords[:, 0] <= x_max)
            horizontal_points = sorted_coords[mask]
            horizontal_points_list = [tuple(c) for c in horizontal_points]
            corrected_points = [p for p in horizontal_points_list if all(abs(p[0] - x) > alpha for x in [x_corners[j], x_corners[j + 1]])]
            horizontal_output.append(tuple(set(corrected_points)))
        
        output.append(horizontal_output)
    
    output_d_array = np.array(output, dtype=object)
    
    return output_d_array

def finding_rmse(vertical_edges, sorted_corners_x, horizontal_edges, sorted_corners_y, pattern):
    horizontal = pattern[0]
    vertical = pattern[1]
    vertical_mse = 0
    horizontal_mse = 0
    
    for i in range(vertical):
        x1, y1 = sorted_corners_x[horizontal * i]
        x2, y2 = sorted_corners_x[horizontal * (i + 1) - 1]
        a = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
        b = y1 - a * x1
        mse = 0
        total_points = 0
        
        for segment in vertical_edges[i]:  
            for x0, y0 in segment:  
                distance = abs((-1) * a * x0 + y0 - b) / math.sqrt(a**2 + 1) if a**2 + 1 != 0 else abs(y0 - b)
                mse += distance ** 2
                total_points += 1
        
        mse /= total_points if total_points > 0 else 1
        mse = math.sqrt(mse)
        vertical_mse += mse
    
    vertical_mse /= vertical
    
    for i in range(horizontal):
        x1, y1 = sorted_corners_y[vertical * i]
        x2, y2 = sorted_corners_y[vertical * (i + 1) - 1]
        a = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
        b = y1 - a * x1
        mse = 0
        total_points = 0
        
        for segment in horizontal_edges[i]:  
            for x0, y0 in segment:  
                distance = abs((-1) * a * x0 + y0 - b) / math.sqrt(a**2 + 1) if a**2 + 1 != 0 else abs(y0 - b)
                mse += distance ** 2
                total_points += 1
        
        mse /= total_points if total_points > 0 else 1
        mse = math.sqrt(mse)
        horizontal_mse += mse
    
    horizontal_mse /= horizontal
    return vertical_mse, horizontal_mse

def draw_edges(vertical_edges, horizontal_edges, pattern, img):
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
    cv2.imwrite('vertical_and_horizontal.jpg', img)
    cv2.imwrite('vertical.jpg', img_1)
    cv2.imwrite('horizontal.jpg', img_2)


path = 'dataset_1\\chess_0.jpg'
pattern = (17, 12)
chess_bin, chess_edges, chess, gray = image_processing(path, (9, 9))
img = chess.copy()
# ret, corners = cv2.findChessboardCorners(chess_bin, (17, 12), None)
# cv2.drawChessboardCorners(chess, (17, 12), corners, ret)
# cv2.imwrite('0.jpg', chess)
cv2.imwrite('chess_bin_final.jpg', chess_bin) 
cv2.imwrite('chess_edges_final.jpg', chess_edges)
list_coordinates, sorted_corners_x, sorted_corners_y = finding_chess_corners(chess_bin, chess_edges, (17, 12))
vertical_edges = finding_chess_vertical_edges(sorted_corners_x, list_coordinates, (17, 12))
horizontal_edges = finding_chess_horizontal_edges(sorted_corners_y, list_coordinates, (17, 12))
draw_edges(vertical_edges, horizontal_edges, (17, 12), chess)
vertical_mse, horizontal_mse = finding_rmse(vertical_edges, sorted_corners_x, horizontal_edges, sorted_corners_y, (17, 12))
final_mse = (vertical_mse + horizontal_mse) / 2
print(vertical_mse)
print(horizontal_mse)
print(final_mse)
