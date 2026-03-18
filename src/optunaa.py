import optuna
import cv2
import numpy as np
from working_on_image import image_processing, finding_chess_corners
from sorting_functions import finding_chess_horizontal_edges, finding_chess_vertical_edges, counting_rmse


def remove_distortion_numerical(image, dist_coeffs, width, height, num_iterations=20):
    x = np.arange(width, dtype=np.float32)
    y = np.arange(height, dtype=np.float32)
    x_mesh, y_mesh = np.meshgrid(x, y)
    
    x_norm_ideal = 2 * x_mesh / (width - 1) - 1
    y_norm_ideal = 2 * y_mesh / (height - 1) - 1
    
    k1, k2, p1, p2, k3 = dist_coeffs
    
    r2_ideal = x_norm_ideal**2 + y_norm_ideal**2
    radial_approx = 1 + k1 * r2_ideal + k2 * r2_ideal**2 + k3 * r2_ideal**3
    x_dist = x_norm_ideal / radial_approx
    y_dist = y_norm_ideal / radial_approx
    
    for _ in range(num_iterations):
        r2 = x_dist**2 + y_dist**2
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        tan_x = 2 * p1 * x_dist * y_dist + p2 * (r2 + 2 * x_dist**2)
        tan_y = p1 * (r2 + 2 * y_dist**2) + 2 * p2 * x_dist * y_dist
        x_dist = (x_norm_ideal - tan_x) / radial
        y_dist = (y_norm_ideal - tan_y) / radial

    scale_factor = 1
    x_dist *= scale_factor
    y_dist *= scale_factor

    map_x = (x_dist + 1) * (width - 1) / 2
    map_y = (y_dist + 1) * (height - 1) / 2
    
    undistorted_image = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                                  
    return undistorted_image


def working(path_to_image):
    if not path_to_image:
        raise ValueError("Image path is empty")

    img = cv2.imread(path_to_image)
    if img is None:
        raise ValueError(f"Failed to load image: {path_to_image}")

    height, width = img.shape[:2]
    pattern = (16, 11)  # Chessboard pattern size

    def objective(trial):
        k1 = trial.suggest_float("k1", 0, 1.1)
        k2 = trial.suggest_float("k2", 0, 0)
        p1 = trial.suggest_float("p1", 0, 0)
        p2 = trial.suggest_float("p2", 0, 0)
        k3 = trial.suggest_float("k3", 0, 0)
        dist_coeffs = [k1, k2, p1, p2, k3]

        try:
            _, _, processed_img, _ = image_processing(path_to_image, (3, 3))
            if processed_img is None:
                print(f"Failed to process image: {path_to_image}")
                return float('inf') 

            corrected_img = remove_distortion_numerical(processed_img, dist_coeffs, width, height)
            cv2.imwrite('corrected_img.jpg', corrected_img)

            # Process the corrected image
            bin_image, edges, img, gray = image_processing('corrected_img.jpg', (3, 3))
            if bin_image is None:
                print(f"Failed to process corrected image: {path_to_image}")
                return float('inf')

            ret, _ = cv2.findChessboardCorners(bin_image, pattern, None)
            if not ret:
                print(f"Chessboard corners not found in image: {path_to_image}")
                return float('inf')

            list_coordinates, sorted_corners_x, sorted_corners_y = finding_chess_corners(bin_image, edges, pattern)
            vertical_edges = finding_chess_vertical_edges(sorted_corners_x, list_coordinates, pattern)
            horizontal_edges = finding_chess_horizontal_edges(sorted_corners_y, list_coordinates, pattern)

            combined_mse = counting_rmse(vertical_edges, sorted_corners_x, horizontal_edges, sorted_corners_y, pattern)
            combined_mse *= 2  

            return combined_mse

        except Exception as e:
            print(f"Error processing image {path_to_image}: {str(e)}")
            return float('inf')  
    seed = 42 # Random const
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))

    try:
        study.optimize(objective, n_trials=200)
        print("The best median RMSE", study.best_value)
        print("The best distortin parametres", study.best_params)
        
        best_params = study.best_params
        best_dist_coeffs = np.array([
            best_params['k1'],
            best_params['k2'],
            best_params['p1'],
            best_params['p2'],
            best_params['k3']
        ], dtype=np.float32)
        
        return best_dist_coeffs
        
    except Exception as e:
        print(f"Optimization error: {e}")
        return None



