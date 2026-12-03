"""Đọc, chuẩn bị và phân vùng ảnh bằng K-means của bài chính."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.model import KMeansModel, assign_clusters


def load_config(path):
    """Đọc cấu hình JSON hợp lệ trong YAML và trả về dictionary."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_image(path):
    """Đọc ảnh, áp dụng hướng EXIF và chuyển về RGB, giữ kích thước sau xoay."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def prepare_image(image, max_side):
    """Thu nhỏ ảnh giữ tỷ lệ và trả ảnh nhỏ cùng ma trận RGB của pixel."""
    if not isinstance(max_side, int) or max_side < 1:
        raise ValueError("train_max_side phải là số nguyên dương.")
    small = image.copy()
    small.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.float64).reshape(-1, 3)
    return small, pixels


def segment_image(image, train_pixels, k, config):
    """Huấn luyện tâm RGB trên ảnh nhỏ rồi gán toàn bộ ảnh gốc theo từng lô."""
    model = KMeansModel(n_clusters=k, n_init=config["n_init"], max_iter=config["max_iter"],
                        tol=config["tol"], random_state=config["random_state"]).build_model()
    model.fit(train_pixels)
    labels, segmented = _segment_with_centers(image, model.cluster_centers_, config["prediction_batch_size"])
    return model, labels, segmented


def save_image_models(results, path):
    """Xuất các bộ tâm đã học theo từng K; mỗi tâm chứa ba tọa độ RGB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"color_space": "RGB", "centers_by_k": {
        str(result["k"]): result["centers_rgb"] for result in results
    }}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def segment_saved_image(image, model_path, k, batch_size=16384):
    """Nạp K tâm RGB đã lưu và trả nhãn pixel cùng ảnh phân vùng, không huấn luyện lại."""
    payload = load_config(model_path)
    if payload["color_space"] != "RGB" or str(k) not in payload["centers_by_k"]:
        raise ValueError("Tệp mô hình không có bộ tâm RGB cho K đã chọn.")
    centers = np.asarray(payload["centers_by_k"][str(k)], dtype=float)
    if centers.shape != (k, 3) or not np.isfinite(centers).all() or np.any((centers < 0) | (centers > 255)):
        raise ValueError("Tâm đã lưu phải có kích thước K × 3 và nằm trong khoảng RGB 0–255.")
    return _segment_with_centers(image, centers, batch_size)


def _segment_with_centers(image, centers, batch_size):
    """Gán pixel vào tâm gần nhất theo từng lô rồi dựng lại ảnh cùng kích thước."""
    image = image.convert("RGB")
    pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("prediction_batch_size phải là số nguyên dương.")
    labels = np.concatenate([assign_clusters(pixels[start:start + batch_size], centers)[0]
                             for start in range(0, len(pixels), batch_size)])
    colors = np.rint(centers[labels]).clip(0, 255).astype(np.uint8)
    segmented = colors.reshape(image.height, image.width, 3)
    return labels, segmented
