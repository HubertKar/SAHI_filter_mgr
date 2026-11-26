from os import path, mkdir
from datetime import date
day = date.today().strftime(r"%d-%m-%Y")
time = date.ctime

filtruj_puste_wycinki: bool = True
all_slices: int = 0
processed_slices: int = 0
czasy_eval = list()
nr_zdj: int = 0

podzial: int = 6
nakladanie: float = 0.4

edges_threshold: int = 100
draw_bbox = True
average_eval_time = 0
total_filtr_time = 0.0
avg_filtr_time_per_slice = 0

# Type of tiles filtration type:
# Types: none (default), canny, sobel, laplacian, entropy
filtr_type = "none"

# Canny parameters
canny_th1: int = 300
canny_th2: int = 400
apertureSize: int = 3

# Sobel parameters
ksize: int = 3
sobel_threshold: int = 100

# Lapclaian parameters
laplacian_threshold: int = 50

# Entropy parameters
entropy_threshold: float = 5

# Variance parameters
variance_threshold = 250

coco_category_list = [
                    { "id": 1, "name": "pedestrian"},
                    { "id": 2, "name": "people"},
                    { "id": 3, "name": "bicycle"},
                    { "id": 4, "name": "car"},
                    { "id": 5, "name": "van"},
                    { "id": 6, "name": "truck"},
                    { "id": 7, "name": "tricycle"},
                    { "id": 8, "name": "awning-tricycle"},
                    { "id": 9, "name": "bus"},
                    { "id": 10, "name": "motor"}]


cases = [
    # {"filtr_type": "canny", "canny_th1": 50, "canny_th2": 150, "apertureSize": 3, "edges_threshold": 500},
    # {"filtr_type": "sobel" "apertureSize": 3, "edges_threshold": 500},
    # {"filtr_type": "laplacian", "edges_threshold": 500},
    # {"filtr_type": "entropy", "entropy_threshold": 2},
    # {"filtr_type": "entropy", "entropy_threshold": 2.5},
    # {"filtr_type": "entropy", "entropy_threshold": 3},
    # {"filtr_type": "entropy", "entropy_threshold": 3.5},
    # {"filtr_type": "entropy", "entropy_threshold": 4},
    # {"filtr_type": "entropy", "entropy_threshold": 4.5},
    # {"filtr_type": "entropy", "entropy_threshold": 5},
    # {"filtr_type": "entropy", "entropy_threshold": 5.5},
    # {"filtr_type": "entropy", "entropy_threshold": 6},
    # {"filtr_type": "entropy", "entropy_threshold": 6.5},
    # {"filtr_type": "entropy", "entropy_threshold": 7},
    # {"filtr_type": "entropy", "entropy_threshold": 7.5},
    # {"filtr_type": "entropy", "entropy_threshold": 8},
    # {"filtr_type": "variance", "variance_threshold": 50},
    # {"filtr_type": "variance", "variance_threshold": 100},
    # {"filtr_type": "variance", "variance_threshold": 150},
    # {"filtr_type": "variance", "variance_threshold": 200},
    # {"filtr_type": "variance", "variance_threshold": 250},
    # {"filtr_type": "variance", "variance_threshold": 300},
    # {"filtr_type": "variance", "variance_threshold": 350},
    # {"filtr_type": "variance", "variance_threshold": 400},
    # {"filtr_type": "variance", "variance_threshold": 500},
    # {"filtr_type": "variance", "variance_threshold": 750},
    # {"filtr_type": "variance", "variance_threshold": 1000},
    # {"filtr_type": "variance", "variance_threshold": 1250},
    # {"filtr_type": "variance", "variance_threshold": 1500},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 100, "edges_threshold": 10000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 100, "edges_threshold": 20000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 100, "edges_threshold": 35000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 5000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 15000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 25000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 200, "edges_threshold": 5000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 200, "edges_threshold": 15000},
    # {"filtr_type": "sobel", "ksize": 1, "sobel_threshold": 150, "edges_threshold": 10000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 50,  "edges_threshold": 15000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 50,  "edges_threshold": 30000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 50,  "edges_threshold": 50000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 100, "edges_threshold": 5000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 100, "edges_threshold": 15000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 100, "edges_threshold": 30000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 150, "edges_threshold": 5000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 150, "edges_threshold": 15000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 200, "edges_threshold": 5000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 25, "edges_threshold": 30000},
    # {"filtr_type": "laplacian", "ksize": 1, "laplacian_threshold": 50, "edges_threshold": 15000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 10000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 18000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 200, "edges_threshold": 8000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 200, "edges_threshold": 11000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 220, "edges_threshold": 5000},

    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 100, "edges_threshold": 40000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 20000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 22000},
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 200, "edges_threshold": 12000},
    # {"filtr_type": "sobel", "ksize": 1, "sobel_threshold": 40, "edges_threshold": 10000},
    # {"filtr_type": "sobel", "ksize": 1, "sobel_threshold": 50, "edges_threshold": 5000},
    {"filtr_type": None},
    {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 22000}
]