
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


# VisDrone final cases
# cases = [
#     {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 400},
#     {"filtr_type": "variance", "variance_threshold": 500},
#     {"filtr_type": "laplacian", "ksize": 3, "laplacian_threshold": 50,  "edges_threshold": 30000},
#     {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 2750},
#     {"filtr_type": "variance", "variance_threshold": 1000}
# ]


# SODA-A final cases
cases = [
    {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 500},
    {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 750},
    {"filtr_type": "local_variance", "local_block_size": 32, "local_variance_threshold": 1000},
    {"filtr_type": "sobel", "ksize": 3, "sobel_threshold": 150, "edges_threshold": 10000},
    {"filtr_type": "laplacian", "ksize": 3, "laplacian_threshold": 100,  "edges_threshold": 15000},
]
