from roboflow import Roboflow
from ultralytics import YOLO

rf = Roboflow(api_key="88QIjOOB04D2cbcCbI5r")

project = rf.workspace("sayed-gamall").project("fire-smoke-detection-yolov11")
dataset = project.version(2).download("yolov11")

print("Dataset downloaded successfully!")
print("Dataset locaiton:", dataset.location)

print("start training\n")

model = YOLO("yolo11n.pt")

results = model.train(
    data = f"{dataset.location}/data.yaml",
    epochs = 100,
    imgsz = 640,
    batch = 16,
    patience = 20,
    name = "fire_smoke_yolo11n_train",
    device = 'cpu',
    exist_ok = True
)


print("Training completed!")
print("result saved at:", results.best)