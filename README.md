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
