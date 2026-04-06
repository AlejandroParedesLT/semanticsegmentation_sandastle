from ultralytics import YOLO
import cv2
from pathlib import Path
import json

model = YOLO("/home/ap794/semantic_segmentation_preprocessing/runs/segment/train9/weights/best.pt")

input_dir = Path("/mnt/x/AI_ML/semantic_segmentation/data/Perspective_Images/Perspective_Images")
output_dir = Path("/mnt/x/AI_ML/predictions")
output_dir.mkdir(parents=True, exist_ok=True)

for img_path in input_dir.glob("*.*"):
    print(f"Processing: {img_path.name}")
    
    results = model.predict(
        source=str(img_path),
        imgsz=640,
        save=False,
        save_txt=False,
        save_crop=False,
        show_labels=True,
        show_conf=False,
        line_width=1
    )
    
    r = results[0]
    
    # Annotated image
    annotated_img = r.plot(labels=True, line_width=1, font_size=0.3)
    cv2.imwrite(str(output_dir / img_path.name), annotated_img)
    
    # Masks and class IDs
    masks_data = []
    if hasattr(r, "masks") and r.masks is not None:
        class_ids = r.boxes.cls if hasattr(r.boxes, "cls") else [0]*len(r.masks.xy)
        for idx, mask_poly in enumerate(r.masks.xy):
            masks_data.append({
                "class": int(class_ids[idx].item()) if hasattr(class_ids[idx], "item") else int(class_ids[idx]),
                "polygon": mask_poly.tolist()
            })
    
    out_json_path = output_dir / f"{img_path.stem}.json"
    with open(out_json_path, "w") as f:
        json.dump(masks_data, f, indent=4)
