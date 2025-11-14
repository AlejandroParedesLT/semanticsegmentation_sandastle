from ultralytics import YOLO
import cv2

# Load your trained weights (change to .pt or .onnx depending on what you exported)
model = YOLO("/home/ap794/semantic_segmentation_preprocessing/runs/segment/train9/weights/best.pt")

# Windows path to the image
# image_path = "/mnt/x/AI_ML/semantic_segmentation/mirando_do_duro/fullly_anotated_dataset/images/val/monforte2.jpg"
image_path="/mnt/x/AI_ML/YOLO_dataset/images/piconha2.jpg"
# # Run prediction
results = model.predict(
    source=image_path,
    imgsz=640,
    save=True,
    save_txt=False,   # Set True if you want YOLO mask annotations saved
    save_crop=False,
    show_labels=True,
    show_conf=False,        # hides confidence
    line_width=1            # makes boxes thinner
)

# Iterate through results and plot with custom font size
for r in results:
    # r.plot() returns the annotated image
    img = r.plot(
        labels=True,        # keep class names
        line_width=1,       # thin boxes
        font_size=0.3       # VERY small labels (default is ~0.5-0.6)
    )

# Save or display
cv2.imwrite("small_labels.jpg", img)

# from ultralytics import YOLO
# import cv2

# # model = YOLO("best.pt")
# results = model(image_path, save=False)

# img = cv2.imread(image_path)

# for r in results:
#     for box in r.boxes:
#         x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
#         cls = int(box.cls)
#         label = model.names[cls]

#         # Small font size
#         cv2.putText(img, label, (x1, y1 - 5),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.4,               # small font scale
#                     (0, 255, 0),       # color
#                     1, cv2.LINE_AA)