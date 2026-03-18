# Automatic Distortion Correction using Optuna

[![Paper](https://img.shields.io/badge/Paper-ARMIMP--2025-blue)](https://elibrary.ru/item.asp?id=83262641&selid=83262759) 
[![Python](https://img.shields.io/badge/Python-3.8%2B-green)](https://www.python.org/)
[![Optuna](https://img.shields.io/badge/Framework-Optuna-orange)](https://optuna.org/)

This repository implements an automated method for finding lens distortion coefficients ($k_1, k_2, k_3, p_1, p_2$) using Bayesian optimization, as described in the research paper:  
**"Automatic selection of distortion parameters on calibration images"** (ARMIMP-2025).

---

## Method Overview

The algorithm automates camera calibration by minimizing a geometric metric (RMSE) that represents the deviation of detected chessboard lines from ideal straight lines.

1.  **Image Processing:** Uses Otsu thresholding and morphological filters to prepare the calibration pattern.
2.  **Feature Detection:** Finds chessboard corners and organizes them into a structured grid.
3.  **Optimization:** Employs the **Optuna** framework (TPE Sampler) to search the parameter space for the best distortion coefficients.

---

##  Project Structure

* `main.py` — **Entry point.** Orchestrates the detection and starts the optimization study.
* `optunaa.py` — **Optimization Engine.** Contains the `objective` function and the numerical distortion model.
* `working_on_image.py` — **Preprocessing.** Handles binarization, edge detection, and corner extraction.
* `sorting_functions.py` — **Geometric Metric.** Logic for sorting corners and calculating the RMSE based on line straightness.
* `wrappering.py` — **Initialization.** Performs the initial detection and visualization before optimization.
* `output.py` — **Export.** Saves visualization results to the disk.

---

##  Usage

### 1. Configuration
Open `main.py` and set your image path and chessboard internal corners count (width, height):
```python
if __name__ == "__main__":
    path_to_image = 'dataset_0/chess_0.jpg' # Path to your distorted image
    chess_pattern_size = (16, 11)          # Number of internal corners
```
### 2. Set Parameter Search Intervals
In `optunaa.py`, within the objective function, you can define the range for each distortion coefficient. This restricts Optuna to searching only within these bounds:
```python
# Example of defining search intervals in optunaa.py
k1 = trial.suggest_float("k1", -0.5, 0.5)
k2 = trial.suggest_float("k2", -0.1, 0.1)
p1 = trial.suggest_float("p1", -0.01, 0.01)
p2 = trial.suggest_float("p2", -0.01, 0.01)
k3 = trial.suggest_float("k3", -0.01, 0.01)
```
### 3. Set Number of Trials
In the `working` function within `optunaa.py`, specify how many iterations Optuna should perform. A higher number of trials typically leads to better accuracy but takes more time:
```python
# In optunaa.py
study.optimize(objective, n_trials=200) # Change 200 to your desired number of trials
```
##  Results
### Terminal Output 
The script will display the Best Median RMSE found and the final optimized set of coefficients ($k_1, k_2, k_3, p_2, p_1$).
You will be able to undistort images using this coefficients.
##  Citations
If you use this code or method in your research, please cite the original paper:

Khavronin I.E., Mamedov Ya.Kh., Ershov E.I. (2025). Automatic selection of distortion parameters on calibration images. Proceedings of the XVIII International Scientific and Technical Conference ARMIMP-2025, Suzdal, pp. 550-553.




























