import numpy as np
import math

def sorting_corners(current_corners, pattern):
    vert_edges = pattern[1] # 12
    horiz_edges = pattern[0] # 17
    verticals = [current_corners[i:i + horiz_edges] for i in range(0, vert_edges * horiz_edges, horiz_edges)]
    verticals = verticals[::-1] 
    vertical_corners = [point for group in verticals for point in group]
    horizontals = []
    for i in range(horiz_edges): 
        horizontal = [vertical[i] for vertical in verticals] 
        horizontals.append(horizontal)
    horizontal_corners = [point for horizontal in horizontals for point in horizontal]
    return vertical_corners, horizontal_corners

def distination_between_corners_y(sorted_corners_y, pattern):
    vert_edges = pattern[1]  
    horiz_edges = pattern[0]  
    y_coords = np.array(sorted_corners_y)[:, 1]
    y_coords = y_coords.reshape(horiz_edges, vert_edges)
    deltas = np.diff(y_coords, axis=0)
    destinations = np.abs(deltas).ravel()
    return destinations

def distination_between_corners_x(sorted_corners_x, pattern):
    vert_edges = pattern[1]
    horiz_edges = pattern[0]
    x_coords = np.array(sorted_corners_x)[:, 0]
    x_coords = x_coords.reshape(vert_edges, horiz_edges)
    deltas = np.diff(x_coords, axis=0)
    destinations = np.abs(deltas).ravel()
    return destinations
# def distination_between_corners_x(sorted_corners_x, pattern):

#     sorted_corners_x = np.array(sorted_corners_x)
    
#     if sorted_corners_x.shape[0] != pattern[0] or sorted_corners_x.shape[1] != pattern[1]:
#         raise ValueError(f"Размер sorted_corners_x ({sorted_corners_x.shape}) не соответствует pattern {pattern}")
    
#     distances = np.zeros((pattern[0], pattern[1] - 1))
    
#     for col in range(pattern[1] - 1):
#         vert1 = sorted_corners_x[:, col]     # Первая вертикаль в паре
#         vert2 = sorted_corners_x[:, col + 1] # Вторая вертикаль в паре
        
#         # Вычисление расстояний между соседними углами в каждой вертикали
#         for row in range(pattern[0] - 1):
#             # Расстояние между соседними углами в vert1
#             dist_vert1 = vert1[row + 1] - vert1[row]
#             # Расстояние между соседними углами в vert2
#             dist_vert2 = vert2[row + 1] - vert2[row]
#             # Среднее расстояние между соседними углами в паре вертикалей
#             distances[row, col] = (dist_vert1 + dist_vert2) / 2
    
#     return distances

def finding_chess_vertical_edges(sorted_corners_x, list_coordinates, pattern):
    vert_edges = pattern[1]
    horiz_edges = pattern[0]
    output = []

    for i in range(vert_edges):
        start_idx = horiz_edges * i
        end_idx = horiz_edges * (i + 1)
        x_corners = [corner[0] for corner in sorted_corners_x[start_idx : end_idx]]
        y_corners = [corner[1] for corner in sorted_corners_x[start_idx : end_idx]]
        coords = np.array(list_coordinates)
        sorted_indices = np.argsort(coords[:, 0])
        sorted_coords = coords[sorted_indices]
        delta = np.min(distination_between_corners_x(sorted_corners_x, pattern)) / 2
        alpha = 25
        
        vertical_output = []
        for j in range(horiz_edges - 1):
            med_x = (x_corners[j] + x_corners[j + 1]) / 2
            y_min = min(y_corners[j], y_corners[j + 1])
            y_max = max(y_corners[j], y_corners[j + 1])

            within_x_range = np.abs(sorted_coords[:, 0] - med_x) <= delta  
            above_y_min = sorted_coords[:, 1] >= y_min  
            below_y_max = sorted_coords[:, 1] <= y_max
            mask = within_x_range & above_y_min & below_y_max
            vertical_points = sorted_coords[mask]
            vertical_points_list = [tuple(c) for c in vertical_points]
            corrected_points = [p for p in vertical_points_list if all(abs(p[1] - y) > alpha for y in [y_corners[j], y_corners[j + 1]])]
            vertical_output.append(tuple(set(corrected_points)))
        
        output.append(vertical_output)
    
    output_d_array = np.array(output, dtype=object)
    
    return output_d_array

def finding_chess_horizontal_edges(sorted_corners_y, list_coordinates, pattern):
        vert_edges = pattern[1]
        horiz_edges = pattern[0]
        output = []
        
        for i in range(horiz_edges):
            start_idx = vert_edges * i
            end_idx = vert_edges * (i + 1)
            y_corners = [corner[1] for corner in sorted_corners_y[start_idx : end_idx]]
            x_corners = [corner[0] for corner in sorted_corners_y[start_idx : end_idx]]
            coords = np.array(list_coordinates)
            sorted_indices = np.argsort(coords[:, 1])
            sorted_coords = coords[sorted_indices]
            delta = min(distination_between_corners_y(sorted_corners_y, pattern)) / 2
            alpha = 25
            
            horizontal_output = []
            for j in range(vert_edges - 1):
                med_y = (y_corners[j] + y_corners[j + 1]) / 2
                x_min = min(x_corners[j], x_corners[j + 1])
                x_max = max(x_corners[j], x_corners[j + 1])
                within_y_range = np.abs(sorted_coords[:, 1] - med_y) <= delta  
                above_x_min = sorted_coords[:, 0] >= x_min  
                below_x_max = sorted_coords[:, 0] <= x_max  
                mask = within_y_range & above_x_min & below_x_max
                horizontal_points = sorted_coords[mask]
                horizontal_points_list = [tuple(c) for c in horizontal_points]
                corrected_points = [p for p in horizontal_points_list if all(abs(p[0] - x) > alpha for x in [x_corners[j], x_corners[j + 1]])]
                horizontal_output.append(tuple(set(corrected_points)))
            
            output.append(horizontal_output)
        
        output_d_array = np.array(output, dtype=object)
        
        return output_d_array

def counting_rmse(vertical_edges, sorted_corners_x, horizontal_edges, sorted_corners_y, pattern):
    horizontal = pattern[0]
    vertical = pattern[1]
    vertical_mse = 0
    horizontal_mse = 0
    
    for i in range(vertical):
        x1, y1 = sorted_corners_x[horizontal * i]
        x2, y2 = sorted_corners_x[horizontal * (i + 1) - 1]
        if x2 == x1 and y2 == y1:
            slope = 0
            intercept = y1
        else:
            slope = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
            intercept = y1 - slope * x1
        mse = 0
        total_points = 0
        
        for segment in vertical_edges[i]:  
            for x0, y0 in segment:  
                distance = abs((-1) * slope * x0 + y0 - intercept) / math.sqrt(slope**2 + 1) if slope**2 + 1 != 0 else abs(y0 - intercept)
                mse += distance ** 2
                total_points += 1
        
        mse /= total_points if total_points > 0 else 1
        mse = math.sqrt(mse)
        vertical_mse += mse
    
    vertical_mse /= vertical
    
    for i in range(horizontal):
        x1, y1 = sorted_corners_y[vertical * i]
        x2, y2 = sorted_corners_y[vertical * (i + 1) - 1]
        if x2 == x1 and y2 == y1:
            slope = 0
            intercept = y1
        else:
            slope = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
            intercept = y1 - slope * x1
        mse = 0
        total_points = 0
        
        for segment in horizontal_edges[i]:  
            for x0, y0 in segment:  
                distance = abs((-1) * slope * x0 + y0 - intercept) / math.sqrt(slope**2 + 1) if slope**2 + 1 != 0 else abs(y0 - intercept)
                mse += distance ** 2
                total_points += 1
        
        mse /= total_points if total_points > 0 else 1
        mse = math.sqrt(mse)
        horizontal_mse += mse
    
    horizontal_mse /= horizontal
    return (vertical_mse + horizontal_mse) / 2
