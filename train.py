import os
from pathlib import Path
import random
import logging
import xml.etree.ElementTree as ET

from ultralytics import YOLO

DATASET_YAML = "dataset/vehicles.yaml"  
BASE_MODEL = "yolov8n.pt"               
EPOCHS = 25
BATCH = 8
IMGSZ = 640
EXP_NAME = "yolov8_finetune"
SAVE_DIR = Path("runs") / "train" / EXP_NAME
RANDOM_SEED = 42
VOC_CLASSES = ["car", "truck", "bus", "motorcycle"]   

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("yolov8-train")


def check_paths():
    p = Path(DATASET_YAML)
    if not p.exists():
        logger.error(f"Dataset YAML not found: {DATASET_YAML}")
        logger.error("Make sure dataset/vehicles.yaml exists and points to your train/test (or train/val) image folders.")
        raise FileNotFoundError(DATASET_YAML)
    logger.info(f"Found dataset YAML: {DATASET_YAML}")

    ds_root = Path("dataset")
    if not ds_root.exists():
        logger.warning("dataset/ directory not found. Create dataset/ with train/ and test/ (or val/) subfolders.")
    else:
        if (ds_root / "annotations").exists():
            logger.info("Found Pascal VOC annotations in dataset/annotations/ - will attempt conversion if needed.")
        if (ds_root / "train").exists():
            logger.info("Found dataset/train/")
        if (ds_root / "test").exists():
            logger.info("Found dataset/test/ (will use as validation if no 'val' defined in YAML)")
        if (ds_root / "labels").exists():
            logger.info("Found dataset/labels/ (existing YOLO labels will be preserved).")


def xml_to_yolo(xml_file: Path, img_w: int, img_h: int, class_map: dict):
    tree = ET.parse(str(xml_file))
    root = tree.getroot()
    yolo_lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in class_map:
            continue
        cls_id = class_map[name]
        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)
        x_center = (xmin + xmax) / 2.0 / img_w
        y_center = (ymin + ymax) / 2.0 / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h
        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
    return yolo_lines


def convert_voc_to_yolo(dataset_root: Path, class_list=VOC_CLASSES):
    anno_dir = dataset_root / "annotations"
    if not anno_dir.exists():
        logger.info("No annotations/ folder found; skipping VOC->YOLO conversion.")
        return

    class_map = {name: i for i, name in enumerate(class_list)}
    logger.info(f"Using class map: {class_map}")

    labels_dir = dataset_root / "labels"
    labels_train = labels_dir / "train"
    labels_test = labels_dir / "test"
    labels_train.mkdir(parents=True, exist_ok=True)
    labels_test.mkdir(parents=True, exist_ok=True)

    xml_files = list(anno_dir.glob("*.xml"))
    if not xml_files:
        logger.info("No XML files found in annotations/; skipping conversion.")
        return

    for xml in xml_files:
        try:
            tree = ET.parse(str(xml))
            root = tree.getroot()
            filename = root.find("filename").text
            size = root.find("size")
            img_w = int(size.find("width").text)
            img_h = int(size.find("height").text)

            img_path_train = dataset_root / "train" / filename
            img_path_test = dataset_root / "test" / filename
            if img_path_train.exists():
                out_label = labels_train / (Path(filename).stem + ".txt")
            elif img_path_test.exists():
                out_label = labels_test / (Path(filename).stem + ".txt")
            else:
                logger.warning(f"Image {filename} referenced in {xml.name} not found under train/ or test/; skipping.")
                continue

            if out_label.exists():
                logger.debug(f"Label exists for {filename}, skipping conversion: {out_label}")
                continue

            yolo_lines = xml_to_yolo(xml, img_w, img_h, class_map)
            if not yolo_lines:
                logger.debug(f"No valid objects for {filename}; writing empty label file.")
            with open(out_label, "w") as f:
                f.write("\n".join(yolo_lines))
            logger.info(f"Wrote YOLO label: {out_label}")

        except Exception as e:
            logger.exception(f"Failed to convert {xml}: {e}")


def pick_one_val_image(dataset_yaml: str):
    import yaml
    with open(dataset_yaml, "r") as f:
        data = yaml.safe_load(f)

    val_path = data.get("val", None)
    ds_root = Path(dataset_yaml).parent
    candidates = []

    if val_path:
        val_dir = Path(val_path)
        if not val_dir.exists():
            val_dir = ds_root / val_dir
        if val_dir.exists():
            candidates.append(val_dir)
    test_dir = ds_root / "test"
    if test_dir.exists():
        candidates.append(test_dir)
    val_dir2 = ds_root / "val"
    if val_dir2.exists():
        candidates.append(val_dir2)

    for d in candidates:
        imgs = list(Path(d).rglob("*.jpg")) + list(Path(d).rglob("*.jpeg")) + list(Path(d).rglob("*.png"))
        if imgs:
            random.seed(RANDOM_SEED)
            return str(random.choice(imgs))

    logger.warning("No validation/test images found in YAML val/test directories; skipping quick predict.")
    return None


def main():
    check_paths()

    ds_root = Path("dataset")
    if (ds_root / "annotations").exists():
        logger.info("Converting Pascal VOC annotations (if any) to YOLO-format labels under dataset/labels/")
        convert_voc_to_yolo(ds_root)
    else:
        logger.info("No annotations/ found; assuming YOLO-format .txt labels already present (dataset/labels/ or dataset/*/).")

    logger.info(f"Loading base model: {BASE_MODEL}")
    model = YOLO(BASE_MODEL)

    try:
        logger.info(f"Model architecture summary:\n{model.model}")
    except Exception:
        pass

    logger.info(f"Starting training: data={DATASET_YAML}, epochs={EPOCHS}, batch={BATCH}, imgsz={IMGSZ}")
    result = model.train(
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        name=EXP_NAME,
        exist_ok=True,
        workers=4
    )

    logger.info("Training finished.")

    best_weights = Path("runs") / "train" / EXP_NAME / "weights" / "best.pt"
    if not best_weights.exists():
        alt = Path("runs") / "train" / EXP_NAME / "weights" / "last.pt"
        if alt.exists():
            best_weights = alt
            logger.info(f"best.pt not found, using {alt}")
        else:
            logger.warning(f"No weights found under runs/train/{EXP_NAME}/weights/. Check training run.")
            best_weights = None
    else:
        logger.info(f"Best weights saved to: {best_weights}")

    val_img = pick_one_val_image(DATASET_YAML)
    if val_img and best_weights:
        logger.info(f"Running quick predict on: {val_img}")
        try:
            trained = YOLO(str(best_weights))
            preds = trained.predict(source=val_img, imgsz=IMGSZ, conf=0.25, save=True)
            logger.info("Prediction complete. Check runs/predict for annotated image(s).")
        except Exception as e:
            logger.exception(f"Quick predict failed: {e}")
    else:
        logger.info("Skipping quick predict (no val/test image or no trained weights).")

    logger.info("All done.")


if __name__ == "__main__":
    main()
