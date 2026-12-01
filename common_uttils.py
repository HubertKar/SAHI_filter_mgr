
all_slices: int = 0
processed_slices: int = 0

edges_threshold: int = 100
draw_bbox = True
average_eval_time = 0
total_filtr_time = 0.0
avg_filtr_time_per_slice = 0

# Types: none (default), canny, sobel, laplacian, entropy, variance
filtr_type = "none"

# Canny parameters
canny_th1: int = 300
canny_th2: int = 400
apertureSize: int = 3

# --- Parametry dla lokalnej wariancji ---
local_block_size = 32               # Rozmiar bloku (np. 32x32 px)
local_variance_threshold = 400.0    # Próg maksymalnej lokalnej wariancji w bloku

# Sobel parameters
ksize: int = 3
sobel_threshold: int = 100

# Lapclaian parameters
laplacian_threshold: int = 50

# Entropy parameters
entropy_threshold: float = 5

# Variance parameters
variance_threshold = 250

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
    # {"filtr_type": None},
    # {"filtr_type": },
    # {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 22000}
    # {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 400}
]

# cases = [
#     {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": thr}
#     for thr in [3000.0, 3250.0]
# ] 
# + [
# #     {"filtr_type": "local_variance", "local_block_size": 64, "local_variance_threshold": thr}
# #     for thr in [250.0, 450.0, 700.0, 1000.0, 1500.0]
# # ]

# cases = [
#     # {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 500},
#     # {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 750},
#     # {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 1000},
#     # {"filtr_type": "laplacian", "ksize": 3, "laplacian_threshold": 100, "edges_threshold": 15000}
#     {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 10000},
# ]


cases = [
    {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 150},
    {"filtr_type": "variance", "variance_threshold": 500},
    {"filtr_type": "laplacian", "ksize": 3, "laplacian_threshold": 50,  "edges_threshold": 30000},
    {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 2750},
    {"filtr_type": "variance", "variance_threshold": 1000}
]

