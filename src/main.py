from wrappering import Wrapper
from pathlib import Path

from optunaa import working

if __name__ == "__main__":
    path_to_image =  'dataset_0\chess_0.jpg' 
    path_to_image = Path(path_to_image)
    chess_pattern_size = (16, 11)
    Wrapper(path_to_image, chess_pattern_size)
    working(path_to_image)
    

