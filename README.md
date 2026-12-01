Struktura plików

dataset - folder ze zbiorami danych VisDrone oraz SODA-A, ze względu na rozmiar plików foldery w repozytorium są puste  
models - folder z 6 detektorami yolo26s wykorzystywanymi w pracy, w każdym folderze znajduje się plik best.pt z wagami oraz pliki pokazujące przebieg treningu
runs - folder w którym zapisywane były wszystkie pliki z predykacjami YOLO oraz SAHI
scripts - folder ze skryptami pomonicznymi:
        - YOLO - skrypty związane z samym detektorem yolo
                - train_yolo.py - plik ustawiający oraz uruchamiający trening modelu YOLO
                - yolo_predict.py - skrypt wykonujący predykcje z użyciem detektora YOLO
                - run_with_time.py - skrypt uruchamiający predykcje z użyciem detektora YOLO wraz z pomiarem czasu
        - Convert - skrypty wykorzystane do konwersji etykiet oraz podziału zdjęć na wycinki do uczenia dedykowanego dla SAHI detektora
        - analyze 
                - analyze_resolution.py - skrypt wykorzystany do analizy rozdzielczości zdjęć i wyznaczenia wartość imgsize
                - analyze_object_count.py - skrypt analizujące liczbę wykrytych obiektów (TP, FP i FN)
                - analyze_tile_coverage.py - skrypt analizujący rozkład zawartości kafelków ile pustych i nie pustych kafelków, ile kafelków zawiera min. 50% obiketu, ile 10-50%, ile skrawki  < 10%
                - analyze_empty_slices.py - skrypt analizujący puste kafelki 
                - analyze_tiles.py - skrypt analizujący ile kafelków odrzuca dany filtr, ile błędnie odrzucono, a ile błędnie pozostawiono
        - others - inne pliki obecnie jest tam tylko skrypt uruchamiający algorytm GOIS
sahi - folder z plikami biblioteki sahi, modyfikowany był wyłącznie plik slicing.py do którego dodano implementacje filtrowania
SODA-mmrotate - folder z plikami oficjalnego ewaluatora SODA-A, plik wykonujący ewaluacje dla zbioru SODA-A znajduje się w: mmrotate/datasets/sodaa_eval/evaluate_sodaa.py
viseval - pliki repozytorium visdrone-det-toolkit-python będącego pythonowym portem oficjalnego ewaluatora VisDrone
common_uttils.py - plik w którym definiowane są parametry filtrowania oraz konfiguracje uruchamiane przez SAHI_predict.py
evaluate.py - skrypt obliczający metryki dla zbioru VisDrone, wykorzystuje port oficjalnego ewaluatora z viseval oraz coco_eval do oblieczenia dodatkowych metryk
SAHI_predict.py - plik uruchamiający algorytm SAHI dla konfiguracji zdefiniowanych w common_uttils oraz zapisuje wyniki predykcji do arkusza sahi_evaluation_results.ods
sahi_evaluation_results.ods - arkusz z wynikami predykcji SAHI oraz ewaluacji
sahi_evaluation_results_analysis.ods - arkusz z analizą wyników
