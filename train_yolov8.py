from ultralytics import YOLO

# Load a pretrained YOLO11 segment model
model = YOLO("yolo11n-seg.pt")

# Train the model
results = model.train(
    data="dataset.yaml",
    epochs=100,
    imgsz=640,
    lr0=0.001,
    augment=True,  # enable augmentations
    degrees=10,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
)

# Export the model to ONNX format
model.export(format="onnx")



# Access the results
for result in results:
    xy = result.masks.xy  # mask in polygon format
    xyn = result.masks.xyn  # normalized
    masks = result.masks.data  # mask in matrix format (num_objects x H x W)