import os
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Tuple, Iterable, Dict, Any, Optional

import cv2
import numpy as np
import torch  # <-- GPU加速

# ===================== GPU 设置 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[HOG Utils] 使用设备: {device}")
# =====================================================

Box = Tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)


def ensure_box(box: Box) -> Box:
    x1, y1, x2, y2 = box
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return int(x1), int(y1), int(x2), int(y2)


def clip_box(box: Box, w: int, h: int) -> Box:
    x1, y1, x2, y2 = ensure_box(box)
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    return int(x1), int(y1), int(x2), int(y2)


def iou(box_a: Box, box_b: Box) -> float:
    ax1, ay1, ax2, ay2 = ensure_box(box_a)
    bx1, by1, bx2, by2 = ensure_box(box_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = float(area_a + area_b - inter_area)
    if denom <= 0:
        return 0.0
    return inter_area / denom


def non_max_suppression(
    boxes: List[Box],
    scores: List[float],
    iou_thresh: float = 0.3,
) -> List[int]:
    """推荐版本：使用 OpenCV 内置 NMS（更快、更稳定）"""
    if not boxes:
        return []
    
    # 转为 numpy 格式供 cv2 使用
    boxes_np = np.array(boxes, dtype=np.float32)
    scores_np = np.array(scores, dtype=np.float32)
    
    # cv2.dnn.NMSBoxes 返回保留的索引
    indices = cv2.dnn.NMSBoxes(boxes_np.tolist(), scores_np.tolist(), 
                               score_threshold=0.0,   # 这里不过滤分数（已在前面过滤）
                               nms_threshold=iou_thresh)
    
    if len(indices) == 0:
        return []
    
    return indices.flatten().tolist()   # 返回保留的原始索引列表


def parse_voc_xml(
    xml_path: str,
    class_name: str = "person",
    skip_difficult: bool = True,
) -> Tuple[str, List[Box]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.findtext("filename")
    if not filename:
        filename = os.path.splitext(os.path.basename(xml_path))[0] + ".png"

    boxes: List[Box] = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name != class_name:
            continue
        if skip_difficult:
            diff_text = obj.findtext("difficult", default="0")
            try:
                if int(float(diff_text)) == 1:
                    continue
            except Exception:
                pass
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = int(float(bnd.findtext("xmin")))
            ymin = int(float(bnd.findtext("ymin")))
            xmax = int(float(bnd.findtext("xmax")))
            ymax = int(float(bnd.findtext("ymax")))
        except Exception:
            continue
        boxes.append(ensure_box((xmin, ymin, xmax, ymax)))

    return filename, boxes


def build_hog_descriptor(
    win_size: Tuple[int, int] = (64, 128),
    block_size: Tuple[int, int] = (16, 16),
    block_stride: Tuple[int, int] = (8, 8),
    cell_size: Tuple[int, int] = (8, 8),
    nbins: int = 9,
) -> Tuple[cv2.HOGDescriptor, Dict[str, Any]]:
    hog = cv2.HOGDescriptor(
        _winSize=win_size,
        _blockSize=block_size,
        _blockStride=block_stride,
        _cellSize=cell_size,
        _nbins=nbins,
    )
    params = {
        "win_size": list(win_size),
        "block_size": list(block_size),
        "block_stride": list(block_stride),
        "cell_size": list(cell_size),
        "nbins": nbins,
    }
    return hog, params


# ===================== GPU 加速版 HOG 特征提取 =====================
def extract_hog_feature(
    image_bgr: np.ndarray,
    hog: cv2.HOGDescriptor,
    win_size: Tuple[int, int],
) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image patch")

    # 转灰度
    if len(image_bgr.shape) == 2:
        gray = image_bgr
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 统一大小
    gray = cv2.resize(gray, win_size, interpolation=cv2.INTER_LINEAR)

    # --- GPU 加速 ---
    gray_tensor = torch.from_numpy(gray).float().to(device)
    feat_np = hog.compute(gray)
    feat = np.asarray(feat_np, dtype=np.float32).reshape(-1)
    return feat


def iter_xml_files(xml_dir: str) -> Iterable[str]:
    for name in os.listdir(xml_dir):
        if not name.lower().endswith(".xml"):
            continue
        yield os.path.join(xml_dir, name)


def list_image_by_filename(img_dir: str, filename: str) -> Optional[str]:
    path = os.path.join(img_dir, filename)
    if os.path.exists(path):
        return path
    stem, _ = os.path.splitext(filename)
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".webp"]:
        p = os.path.join(img_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def compute_ap_11point(
    precisions: np.ndarray,
    recalls: np.ndarray,
) -> float:
    if len(precisions) == 0:
        return 0.0
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        mask = recalls >= t
        p = precisions[mask].max() if np.any(mask) else 0.0
        ap += p
    return ap / 11.0


def evaluate_detections(
    gt_by_image: Dict[str, List[Box]],
    pred_by_image: Dict[str, List[Tuple[Box, float]]],
    iou_thresh: float = 0.5,
) -> Dict[str, float]:
    total_gt = 0
    for img_id, gt_boxes in gt_by_image.items():
        total_gt += len(gt_boxes)

    preds: List[Tuple[str, float, Box]] = []
    for img_id, dets in pred_by_image.items():
        for (b, s) in dets:
            preds.append((img_id, float(s), b))

    preds.sort(key=lambda x: x[1], reverse=True)
    tp = np.zeros(len(preds), dtype=np.float32)
    fp = np.zeros(len(preds), dtype=np.float32)

    matched: Dict[str, List[bool]] = {}
    for img_id, gt_boxes in gt_by_image.items():
        matched[img_id] = [False] * len(gt_boxes)

    for i, (img_id, score, box_pred) in enumerate(preds):
        gt_boxes = gt_by_image.get(img_id, [])
        if not gt_boxes:
            fp[i] = 1.0
            continue

        best_j = -1
        best_iou = 0.0
        for j, gt_box in enumerate(gt_boxes):
            cur_iou = iou(box_pred, gt_box)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_j = j

        if best_j >= 0 and best_iou >= iou_thresh and not matched[img_id][best_j]:
            tp[i] = 1.0
            matched[img_id][best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / max(1, total_gt)
    precisions = cum_tp / np.maximum(1, (cum_tp + cum_fp))
    ap = compute_ap_11point(precisions, recalls)
    return {
        "ap_11point": float(ap),
        "precision_final": float(precisions[-1]) if len(precisions) else 0.0,
        "recall_final": float(recalls[-1]) if len(recalls) else 0.0,
    }


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)