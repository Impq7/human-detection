# 屏蔽 OpenCV 警告
import sys
import os
if sys.platform not in ("win32", "cygwin"):
    # Linux / macOS 下直接关闭 stderr 文件描述符
    null_fd = os.open(os.devnull, os.O_RDWR)
    os.dup2(null_fd, 2)
else:
    # Windows 兼容
    sys.stderr = open(os.devnull, 'w')


os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
import warnings
warnings.filterwarnings("ignore")
import argparse
from typing import List, Tuple, Dict, Any

import cv2
import joblib
import numpy as np
import torch

from hog_svm_utils import (
    build_hog_descriptor,
    clip_box,
    iou,
    non_max_suppression,
    parse_voc_xml,
    iter_xml_files,
    list_image_by_filename,
    evaluate_detections,
    Box,
)

# ===================== GPU 设置 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 运行设备: {device}")
# =====================================================


def parse_scales(s: str) -> List[float]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


def draw_boxes(image_bgr: np.ndarray, boxes: List[Box], color: Tuple[int, int, int], labels: List[str] = None) -> np.ndarray:
    img = image_bgr.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if labels is not None and i < len(labels):
            cv2.putText(img, labels[i], (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="hog_svm_person.joblib")
    parser.add_argument("--test_img_dir", default="dataset/Test/JPEGImages")
    parser.add_argument("--test_anno_dir", default="dataset/Test/Annotations")

    parser.add_argument("--vis_dir", default="outputs_vis")
    parser.add_argument("--score_thresh", type=float, default=0.8)      # 推荐从 0.5 开始调
    parser.add_argument("--nms_iou_thresh", type=float, default=0.15)   # 推荐 0.2~0.3
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--scales", default="1.8,1.5,1.0,0.8,0.6,0.4")
    parser.add_argument("--max_images", type=int, default=-1)

    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--iou_eval_thresh", type=float, default=0.5)

    args = parser.parse_args()

    # 加载模型
    model: Dict[str, Any] = joblib.load(args.model)
    svm = model["svm"]
    hog_params = model["hog_params"]
    win_size = tuple(model["win_size"])
    class_name = model.get("class_name", "person")

    hog, _ = build_hog_descriptor(
        win_size=tuple(hog_params["win_size"]),
        block_size=tuple(hog_params["block_size"]),
        block_stride=tuple(hog_params["block_stride"]),
        cell_size=tuple(hog_params["cell_size"]),
        nbins=int(hog_params["nbins"]),
    )

    os.makedirs(args.vis_dir, exist_ok=True)
    scales = parse_scales(args.scales)

    gt_by_image: Dict[str, List[Box]] = {}
    pred_by_image: Dict[str, List[Tuple[Box, float]]] = {}

    xml_paths = sorted(list(iter_xml_files(args.test_anno_dir)))
    if args.max_images > 0:
        xml_paths = xml_paths[: args.max_images]

    total_images = len(xml_paths)
    processed = 0

    print(f"\n[开始检测] 测试集共 {total_images} 张图片\n")

    # ===================== SVM 迁移到 GPU =====================
    svm_coef = torch.tensor(svm.coef_, dtype=torch.float32, device=device)
    svm_intercept = torch.tensor(svm.intercept_, dtype=torch.float32, device=device)
    # ==========================================================

    win_w, win_h = win_size
    step = max(1, args.step)

    for xml_path in xml_paths:
        processed += 1
        filename, gt_boxes = parse_voc_xml(xml_path, class_name=class_name, skip_difficult=True)
        img_path = list_image_by_filename(args.test_img_dir, filename)
        if img_path is None:
            continue
        image = cv2.imread(img_path)
        if image is None:
            continue

        img_id = os.path.splitext(os.path.basename(filename))[0]
        gt_by_image[img_id] = gt_boxes
        H, W = image.shape[:2]
        pred_boxes: List[Box] = []
        pred_scores: List[float] = []

        for scale in scales:
            if scale <= 0:
                continue
            new_w = int(W * scale)
            new_h = int(H * scale)
            if new_w < win_w or new_h < win_h:
                continue

            scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # ===================== 关键优化：dense HOG + batch SVM =====================
            # 一次性计算该尺度下所有滑动窗口的 HOG 特征（OpenCV 内部高度优化）
            descriptors = hog.compute(scaled, winStride=(step, step))

            # 计算窗口数量
            num_steps_y = ((new_h - win_h) // step) + 1
            num_steps_x = ((new_w - win_w) // step) + 1
            num_windows = num_steps_y * num_steps_x

            if num_windows == 0:
                continue

            # reshape 成 (num_windows, feat_dim)
            descriptors = descriptors.reshape(num_windows, -1).astype(np.float32)

            # GPU batch 推理（极快）
            feat_tensor = torch.from_numpy(descriptors).to(device)
            scores = (feat_tensor @ svm_coef.T + svm_intercept).squeeze(-1)
            scores = scores.cpu().numpy()

            # 恢复坐标并过滤
            for i in range(num_windows):
                score = float(scores[i])
                if score < args.score_thresh:
                    continue

                y_idx = i // num_steps_x
                x_idx = i % num_steps_x
                x = x_idx * step
                y = y_idx * step

                # 映射回原图坐标
                x1 = int(x / scale)
                y1 = int(y / scale)
                x2 = int((x + win_w) / scale)
                y2 = int((y + win_h) / scale)

                box = clip_box((x1, y1, x2, y2), W, H)
                pred_boxes.append(box)
                pred_scores.append(score)
            # =============================================================================

        # NMS
        keep = non_max_suppression(pred_boxes, pred_scores, iou_thresh=args.nms_iou_thresh)
        final_boxes = [pred_boxes[i] for i in keep]
        final_scores = [pred_scores[i] for i in keep]
        pred_by_image[img_id] = list(zip(final_boxes, final_scores))

        # 保存可视化
        vis = image.copy()
        gt_labels = [f"GT" for _ in gt_boxes]
        pred_labels = [f"{s:.2f}" for s in final_scores]
        vis = draw_boxes(vis, gt_boxes, color=(0, 255, 0), labels=gt_labels)
        vis = draw_boxes(vis, final_boxes, color=(0, 0, 255), labels=pred_labels)
        out_path = os.path.join(args.vis_dir, f"{img_id}_pred.png")
        cv2.imwrite(out_path, vis)

        print(f"\r[检测进度] {processed}/{total_images} | {img_id} gt={len(gt_boxes)} pred={len(final_boxes)}", end="")

    print("\n\n[✅ 检测完成]")

    if args.eval:
        print("\n[评估中...]")
        metrics = evaluate_detections(gt_by_image, pred_by_image, iou_thresh=args.iou_eval_thresh)
        print("\n===== 📊 评估结果 =====")
        for k, v in metrics.items():
            print(f"{k}: {v}")
        with open(os.path.join(args.vis_dir, "eval_result.txt"), "w", encoding="utf-8") as f:
            for k, v in metrics.items():
                f.write(f"{k}: {v}\n")


if __name__ == "__main__":
    main()