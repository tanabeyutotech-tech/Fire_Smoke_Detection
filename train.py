from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.train(
    data = f"{dataset.location}/data.yaml",
    epochs = 150,
    imgsz = 640,
    batch = 16,
    patience = 20,
    name = "fire_smoke_yolo11n_train",
    device = 0,
    exist_ok = True
)

print("Training completed!")