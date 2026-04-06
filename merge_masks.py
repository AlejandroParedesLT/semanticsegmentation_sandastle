import os
import json
from glob import glob
from shapely.ops import unary_union
from shapely.geometry import Polygon
from collections import defaultdict
import supervisely as sly

# === Settings ===
input_folder = "/mnt/x/AI_ML/semantic_segmentation/mirando_do_duro/fullly_anotated_dataset/mirandododuroselected/ann"
output_folder = "/mnt/x/AI_ML/semantic_segmentation/mirando_do_duro/fullly_anotated_dataset/merged"
epsilon = 7.0  # buffer in pixels


# === Class mapping ===
all_classes = set()
for jf in glob(os.path.join(input_folder, "*.json")):
    with open(jf) as f:
        ann = json.load(f)
    for obj in ann.get("objects", []):
        all_classes.add(obj.get("classTitle"))
class_map = {cls: i for i, cls in enumerate(sorted(all_classes))}

# === Process each JSON ===
for jf in glob(os.path.join(input_folder, "*.json")):
    with open(jf) as f:
        ann = json.load(f)

    if "size" not in ann:
        continue
    W, H = ann["size"]["width"], ann["size"]["height"]

    instances = defaultdict(list)

    for idx, obj in enumerate(ann.get("objects", [])):
        cid = obj.get("classTitle", "Unknown")
        inst = obj.get("instance", idx)

        # Handle polygons
        if "points" in obj:
            pts = obj["points"].get("exterior") or []
            if len(pts) >= 3:
                try:
                    poly = Polygon(pts)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    instances[(inst, cid)].append(poly)
                except Exception as e:
                    print(f"Polygon error: {e}")

        # Handle bitmaps using official decoder
        if "bitmap" in obj:
            try:
                bmp = sly.Bitmap(obj["bitmap"]["data"], obj["bitmap"]["origin"])
                mask = bmp.to_numpy(H, W)  # full-sized mask
                contours, _ = sly.image.cv2.find_contours(mask)
                for c in contours:
                    if len(c) >= 3:
                        poly = Polygon(c[:, 0, :])
                        if not poly.is_valid:
                            poly = poly.buffer(0)
                        instances[(inst, cid)].append(poly)
            except Exception as e:
                print(f"Bitmap error: {e}")

    # Merge polygons for each instance
    merged_objects = []
    for (inst, cid), polys in instances.items():
        merged = unary_union([p.buffer(epsilon) for p in polys]).buffer(-epsilon)
        merged_objects.append((cid, merged))

    # Export YOLOv8 format
    base = os.path.splitext(os.path.basename(jf))[0]
    out_path = os.path.join(output_folder, base + ".txt")
    with open(out_path, "w") as f:
        for cid, geom in merged_objects:
            cls_id = class_map[cid]
            if geom.geom_type == "Polygon":
                polys = [geom]
            else:
                polys = list(geom.geoms)
            for p in polys:
                x, y = p.exterior.xy
                coords = " ".join(f"{x[i]/W:.6f} {y[i]/H:.6f}" for i in range(len(x)))
                f.write(f"{cls_id} {coords}\n")

print("✅ Done exporting merged YOLOv8 polygons.")
print("Class map:", class_map)

