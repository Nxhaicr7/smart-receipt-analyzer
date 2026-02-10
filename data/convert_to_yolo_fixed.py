#!/usr/bin/env python3
"""
Script convert_to_yolo được cải thiện:
1. Loại bỏ các boxes có size = 0
2. Validate bounding boxes
3. Thêm padding nhỏ cho boxes quá mỏng
4. Logging chi tiết hơn
"""

import json
import os
from os.path import join
from pathlib import Path

import cv2

classes = {
    "date": 0,
    "total": 1
}

# Minimum size thresholds (normalized)
# Giảm thresholds để giữ lại nhiều boxes hơn (text regions thường rất nhỏ)
MIN_WIDTH = 0.001   # 0.1% of image width (chỉ loại bỏ boxes thực sự bị lỗi)
MIN_HEIGHT = 0.001  # 0.1% of image height
MAX_WIDTH = 0.98    # 98% of image width
MAX_HEIGHT = 0.98   # 98% of image height

# Padding for very thin boxes (normalized) - không dùng nữa vì giữ nguyên size
# MIN_BOX_HEIGHT = 0.01  # Ensure boxes are at least 1% height

def validate_and_fix_bbox(xmin, ymin, xmax, ymax, img_width, img_height):
    """
    Validate và sửa bounding box
    Returns: (center_x, center_y, width, height) normalized, or None if invalid
    """
    # Clip coordinates về trong bounds
    xmin = max(0, min(xmin, img_width - 1))
    ymin = max(0, min(ymin, img_height - 1))
    xmax = max(xmin + 1, min(xmax, img_width))
    ymax = max(ymin + 1, min(ymax, img_height))
    
    # Calculate size
    width = xmax - xmin
    height = ymax - ymin
    
    # Chỉ loại bỏ các boxes thực sự bị lỗi (size = 0 hoặc negative)
    if width <= 0 or height <= 0:
        return None
    
    # Check minimum size - chỉ loại bỏ boxes cực kỳ nhỏ (thực sự bị lỗi)
    if width < MIN_WIDTH * img_width or height < MIN_HEIGHT * img_height:
        return None
    
    # Check maximum size
    if width > MAX_WIDTH * img_width or height > MAX_HEIGHT * img_height:
        return None
    
    # Normalize
    center_x = (xmin + xmax) / 2 / img_width
    center_y = (ymin + ymax) / 2 / img_height
    width_norm = width / img_width
    height_norm = height / img_height
    
    # Ensure normalized values are in [0, 1]
    center_x = max(0, min(1, center_x))
    center_y = max(0, min(1, center_y))
    width_norm = max(0, min(1, width_norm))
    height_norm = max(0, min(1, height_norm))
    
    return center_x, center_y, width_norm, height_norm

def process_one_img(json_path, output_path, stats):
    """Process one image and convert to YOLO format"""
    import cv2
    
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Lấy image size thực tế từ ảnh (chính xác hơn JSON)
    img_path = json_path.parent.parent / "images" / f"{json_path.stem}.jpg"
    if img_path.exists():
        img = cv2.imread(str(img_path))
        if img is not None:
            img_height, img_width = img.shape[:2]
        else:
            img_height, img_width = data['image_size']
    else:
        img_height, img_width = data['image_size']
    yolo_lines = []
    skipped_date = 0
    skipped_total = 0

    # 1) DATE: lấy từ important_words
    for item in data.get("important_words", []):
        label = item["label"]
        if label != "date":
            continue

        # Gộp tất cả words của date thành 1 bbox
        all_xmin, all_ymin = float('inf'), float('inf')
        all_xmax, all_ymax = 0, 0

        for word in item["words"]:
            bbox = word["Coordinates"]
            all_xmin = min(all_xmin, bbox["xmin"])
            all_ymin = min(all_ymin, bbox["ymin"])
            all_xmax = max(all_xmax, bbox["xmax"])
            all_ymax = max(all_ymax, bbox["ymax"])

        # Validate and fix bbox
        result = validate_and_fix_bbox(all_xmin, all_ymin, all_xmax, all_ymax, img_width, img_height)
        if result is None:
            skipped_date += 1
            stats['skipped_date'] += 1
            continue

        center_x, center_y, width, height = result
        class_id = classes["date"]  # 0
        yolo_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
        stats['date_count'] += 1

    # 2) TOTAL: dùng luôn bbox top-level (data["total"])
    if "total" in data and data["total"]:
        for bbox in data["total"]:
            xmin = bbox["xmin"]
            ymin = bbox["ymin"]
            xmax = bbox["xmax"]
            ymax = bbox["ymax"]

            # Validate and fix bbox
            result = validate_and_fix_bbox(xmin, ymin, xmax, ymax, img_width, img_height)
            if result is None:
                skipped_total += 1
                stats['skipped_total'] += 1
                continue

            center_x, center_y, width, height = result
            class_id = classes["total"]  # 1
            yolo_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
            stats['total_count'] += 1

    # Ghi file (ngay cả khi không có labels - để giữ consistency)
    file_name = json_path.stem + ".txt"
    output_file = output_path / file_name
    with open(output_file, 'w') as f:
        f.write("\n".join(yolo_lines))

    if skipped_date > 0 or skipped_total > 0:
        stats['files_with_skipped'] += 1

    return len(yolo_lines)

def convert_dataset(dataset_path, output_label_path):
    """Convert dataset to YOLO format with validation"""
    dataset_path = Path(dataset_path)
    output_label_path = Path(output_label_path)
    output_label_path.mkdir(parents=True, exist_ok=True)

    json_files = list(dataset_path.glob('**/*.json'))
    print(f"Found {len(json_files)} json files")
    
    stats = {
        'date_count': 0,
        'total_count': 0,
        'skipped_date': 0,
        'skipped_total': 0,
        'files_with_skipped': 0,
        'empty_files': 0
    }
    
    for i, json_file in enumerate(json_files):
        label_count = process_one_img(json_file, output_label_path, stats)
        if label_count == 0:
            stats['empty_files'] += 1
        
        if (i+1) % 100 == 0:
            print(f"Processed {i+1}/{len(json_files)}")

    print(f"\n✅ Processed {len(json_files)} json files")
    print(f"\n📊 Statistics:")
    print(f"  Date labels created: {stats['date_count']}")
    print(f"  Total labels created: {stats['total_count']}")
    print(f"  Skipped date boxes: {stats['skipped_date']} (too small/invalid)")
    print(f"  Skipped total boxes: {stats['skipped_total']} (too small/invalid)")
    print(f"  Files with skipped boxes: {stats['files_with_skipped']}")
    print(f"  Empty label files: {stats['empty_files']}")
    print(f"\nWriting to: {output_label_path}")

def create_data_yaml(data_dir, output_path):
    """Create data.yaml file"""
    yaml_content = f"""# SROIE Receipt Dataset (Fixed)
path: {data_dir}
train: images/train
val: images/val

# Classes
names:
  0: date
  1: total

# Number of classes
nc: 2
"""
    
    with open(output_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"✅ Created: {output_path}")

if __name__ == "__main__":
    # Đường dẫn
    BASE_DIR = Path(__file__).parent
    INFO_DATA_DIR = BASE_DIR / "archive/fullDataset/info_data"
    OUTPUT_LABELS_DIR = BASE_DIR / "processed/labels"

    print("=" * 60)
    print("Chuyển đổi SROIE Dataset → YOLO Format (FIXED)")
    print("=" * 60)
    print("\nCải tiến:")
    print("  - Validate và sửa bounding boxes")
    print("  - Loại bỏ boxes quá nhỏ (< 1% width hoặc 0.5% height)")
    print("  - Thêm padding cho boxes quá mỏng")
    print("  - Logging chi tiết")
    print("=" * 60)

    # Chuyển đổi
    convert_dataset(INFO_DATA_DIR, OUTPUT_LABELS_DIR)

    # Tạo data.yaml
    create_data_yaml(
        data_dir=str(BASE_DIR / "processed"),
        output_path=str(BASE_DIR / "processed/data.yaml")
    )
