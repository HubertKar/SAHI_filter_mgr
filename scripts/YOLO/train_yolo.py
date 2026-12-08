from ultralytics import YOLO

# Load a model
model = YOLO("yolo26s-obb.pt")

results = model.train(
    data="/home/karolak/MGR/Modified_SAHI/datasets/SODA-A_sliced_640_0_2/soda_a.yaml",
    task="obb",
    epochs=100,
    imgsz=640,
    batch=32,
    device=1,
    workers=16,            
    cache="disk",           
    amp=True,              
    optimizer="auto",      
    save=True,             
    save_period=10         
)

print("Results saved to directory:", results.save_dir)

print("--- Validation Metrics ---")
print("mAP50-95:", results.results_dict["metrics/mAP50-95(B)"])  
print("mAP50:", results.results_dict["metrics/mAP50(B)"])        
print("Precision:", results.results_dict["metrics/precision(B)"])
print("Recall:", results.results_dict["metrics/recall(B)"])