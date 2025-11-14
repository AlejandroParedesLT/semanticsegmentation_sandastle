from ultralytics import YOLO

# Load a pretrained YOLO11 segment model
model = YOLO("yolo11n-seg.pt")

results = model.train(
    data="dataset_specs.yaml",
    batch=8,
    epochs=30000,
    imgsz=640,
    lr0=0.001,

    # Core augmentations
    augment=True,
    degrees=20,      # rotation
    translate=0.2,   # shift
    scale=0.7,       # zoom range
    shear=10,
    perspective=0.001,

    # Color augmentations
    hsv_h=0.005,
    hsv_s=0.2,
    hsv_v=0.2,

    # More geometric chaos
    flipud=0.3,
    fliplr=0.6,
    mosaic=1.0,      # 4 images stitched into 1
    mixup=0.2,       # blending two images

    # Strong augmentation suite (YOLO's equivalent of turning the distortion knob to 11)
    copy_paste=0.3,
)

# Export the model to ONNX format
model.export(format="onnx")