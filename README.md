## Struktura repozytorium
```text
SAHI_filter_mgr/
├── dataset/                              # Zbiory danych VisDrone oraz SODA-A (puste katalogi ze względu na rozmiar plików)
├── models/                               # Wytrenowane modele YOLO26s (6 wariantów; w każdym wagi best.pt oraz wykresy treningu)
├── runs/                                 # Zapisane wyniki predykcji modeli YOLO oraz algorytmu SAHI
├── sahi/                                 # Zmodyfikowana biblioteka SAHI (filtrowanie kafelków zaimplementowano w slicing.py)
├── SODA-mmrotate/                        # Oficjalny ewaluator SODA-A (skrypt: mmrotate/datasets/sodaa_eval/evaluate_sodaa.py)
├── viseval/                              # Pythonowy port oficjalnego ewaluatora VisDrone (visdrone-det-toolkit-python)
├── scripts/                              # Skrypty pomocnicze
│   ├── YOLO/                             # Skrypty związane bezpośrednio z detektorem YOLO26s
│   │   ├── train_yolo.py                 # Konfiguracja i uruchamianie treningu modelu YOLO
│   │   ├── yolo_predict.py               # Wykonywanie predykcji z użyciem samodzielnego detektora YOLO
│   │   └── run_with_time.py              # Predykcje detektorem YOLO wraz z pomiarem czasu inferencji
│   ├── Convert/                          # Skrypty do konwersji etykiet oraz podziału zdjęć na wycinki do treningu
│   ├── analyze/                          # Skrypty analityczne i statystyczne
│   │   ├── analyze_resolution.py         # Analiza rozdzielczości obrazów i wyznaczenie parametru imgsz
│   │   ├── analyze_object_count.py       # Zliczanie obiektów (TP, FP, FN) dla zadanych progów conf i IoU
│   │   ├── analyze_tile_coverage.py      # Rozkład zawartości kafelków (puste, niepuste, pokrycie obiektów: <10%, 10–50%, >=50%)
│   │   ├── analyze_empty_slices.py       # Analiza pustych kafelków w zbiorach danych
│   │   └── analyze_tiles.py              # Ocena skuteczności filtrów (liczba kafelków odrzuconych, fałszywie odrzuconych i pozostawionych)
│   └── others/                           # Pozostałe skrypty eksperymentalne (m.in. implementacja algorytmu GOIS)
├── common_uttils.py                      # Definicje parametrów filtrowania oraz konfiguracji uruchamianych przez SAHI_predict.py
├── evaluate.py                           # Obliczanie metryk dla zbioru VisDrone (port viseval oraz dodatkowe metryki coco_eval)
├── SAHI_predict.py                       # Główny skrypt uruchamiający SAHI dla konfiguracji z common_uttils.py i zapisujący wyniki
├── sahi_evaluation_results.ods           # Arkusz z surowymi wynikami predykcji SAHI oraz ewaluacji
└── sahi_evaluation_results_analysis.ods  # Arkusz ze zbiorczą analizą wyników i wykresami
```



## Wymagania i środowiska uruchomieniowe

Ze względu na zależności bibliotek wykorzystywanych przez oficjalny ewaluator zbioru SODA-A (`mmrotate` / `mmdet`), eksperymenty w projekcie zostały podzielone na **dwa odseparowane środowiska wirtualne**.

### 1. Środowisko główne (trening YOLO26s, zmodyfikowane SAHI, analiza i ewaluacja VisDrone)

| Program / Biblioteka | Wersja | Opis |
| :--- | :--- | :--- |
| `python` | 3.12 | Język programowania |
| `NVIDIA CUDA Toolkit` | 12.4 | Środowisko obliczeń GPU |
| `NVIDIA cuDNN` | 90100 | Akceleracja sieci neuronowych na GPU |
| `pip` | 24.0 | Menedżer pakietów języka Python |
| `torch` | 2.6.0+cu124 | Framework głębokiego uczenia |
| `torchvision` | 0.21.0+cu124 | Zbiory danych i modele wizyjne dla PyTorch |
| `ultralytics` | 8.4.142 | Framework rodziny modeli YOLO |
| `sahi` | 0.12.6 | Kafelkowanie obrazu dla małych obiektów (wersja bazowa dla modyfikacji) |
| `opencv-python` | 5.0.0.93 | Przetwarzanie obrazu i wizja komputerowa |
| `Pillow` | — | Wczytywanie i podstawowe operacje na plikach graficznych |
| `numpy` | 2.5.2 | Obliczenia numeryczne i macierzowe |
| `scipy` | 1.18.1 | Zaawansowane obliczenia naukowe |
| `scikit-image` | 0.26.0 | Przetwarzanie i analiza obrazów |
| `shapely` | 2.1.2 | Przetwarzanie obiektów geometrycznych (indeksowanie przestrzenne `STRtree`) |
| `pycocotools` | 2.0.11 | Obsługa formatu i metryk COCO |
| `pandas` | 3.0.5 | Analiza danych tabelarycznych |
| `odfpy` | — | Obsługa zapisu i odczytu arkuszy w formacie OpenDocument (`.ods`) |
| `PyYAML` | 6.0.3 | Obsługa konfiguracji w formacie YAML |
| `tqdm` | — | Wyświetlanie pasków postępu podczas przetwarzania zbiorów danych |

### 2. Środowisko ewaluatora SODA-A (`evaluate_sodaa.py`)

Uruchomienie skryptu `SODA-mmrotate/mmrotate/datasets/sodaa_eval/evaluate_sodaa.py` wymaga osobnego środowiska ze starszymi wersjami PyTorch oraz NumPy, kompatybilnymi z pakietami `mmrotate` oraz `mmdet`:

| Biblioteka | Wersja | Opis |
| :--- | :--- | :--- |
| `python` | 3.12 | Język programowania |
| `torch` | 2.1.2+cu121 | Framework głębokiego uczenia |
| `torchvision` | 0.16.2+cu121 | Zbiory danych i modele wizyjne dla PyTorch |
| `mmrotate` | 0.3.4 | Biblioteka detekcji obiektów zorientowanych (OBB) |
| `mmdet` | 2.28.2 | Framework detekcji obiektów i segmentacji instancji |
| `ultralytics` | 8.4.175 | Framework rodziny modeli YOLO |
| `opencv-python` | 4.9.0.80 | Przetwarzanie obrazu i wizja komputerowa |
| `numpy` | 1.26.4 | Obliczenia numeryczne i macierzowe |
| `scipy` | 1.13.1 | Zaawansowane obliczenia naukowe |
