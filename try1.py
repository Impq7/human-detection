# try1.py - 适配 OpenCV 4.11.0 的稳定版 HOG+SVM 行人检测
import sys
import os
import argparse
import traceback
from typing import List, Tuple, Dict

import cv2
import numpy as np

# ===================== 屏蔽警告 =====================
if sys.platform.startswith('win'):
    sys.stderr = open(os.devnull, 'w')
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
import warnings
warnings.filterwarnings("ignore")

from hog_svm_utils import (
    parse_voc_xml,
    iter_xml_files,
    list_image_by_filename,
    evaluate_detections,
    Box,
    non_max_suppression,
    clip_box,
)

print(f"[INFO] OpenCV 版本: {cv2.__version__}")
print("[INFO] 使用设备: CPU (强制稳定模式)")

def draw_boxes(image: np.ndarray, boxes: List[Box], color: Tuple[int, int, int], 
               labels: List[str] = None) -> np.ndarray:
    img = image.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if labels and i < len(labels):
            cv2.putText(img, labels[i], (x1, max(10, y1 - 5)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def main():
    parser = argparse.ArgumentParser(description="HOG+SVM 行人检测测试 (OpenCV 4.11 适配版)")
    
    parser.add_argument("--test_img_dir", default="dataset/Test/JPEGImages")
    parser.add_argument("--test_anno_dir", default="dataset/Test/Annotations")
    parser.add_argument("--vis_dir", default="outputs_vis")
    
    parser.add_argument("--score_thresh", type=float, default=0.5)
    parser.add_argument("--nms_iou_thresh", type=float, default=0.3)
    parser.add_argument("--win_stride", type=int, default=16)      # 增大步长提高稳定性
    parser.add_argument("--padding", type=int, default=8)
    parser.add_argument("--scale", type=float, default=1.1)        # 保守尺度
    parser.add_argument("--max_images", type=int, default=-1)      # 先测试50张
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--iou_eval_thresh", type=float, default=0.5)

    args = parser.parse_args()

    os.makedirs(args.vis_dir, exist_ok=True)

    # 初始化 HOG（与 work2.ipynb 完全一致）
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    print("[INFO] HOG + 默认行人检测器初始化完成 (使用 OpenCV 默认 SVM)")

    xml_paths = sorted(list(iter_xml_files(args.test_anno_dir)))
    if args.max_images > 0:
        xml_paths = xml_paths[:args.max_images]

    gt_by_image: Dict[str, List[Box]] = {}
    pred_by_image: Dict[str, List[Tuple[Box, float]]] = {}

    print(f"\n[开始测试] 共 {len(xml_paths)} 张图片\n")

    for idx, xml_path in enumerate(xml_paths, 1):
        try:
            filename, gt_boxes = parse_voc_xml(xml_path, class_name="person", skip_difficult=True)
            img_path = list_image_by_filename(args.test_img_dir, filename)
            if img_path is None:
                print(f"[跳过] 图片未找到: {filename}")
                continue

            image = cv2.imread(img_path)
            if image is None:
                print(f"[跳过] 图片读取失败: {filename}")
                continue

            img_id = os.path.splitext(os.path.basename(filename))[0]
            gt_by_image[img_id] = gt_boxes

            # ===================== 关键修复：适配 OpenCV 4.11 =====================
            # 移除 finalThreshold 参数（新版本已不支持或参数名不同）
            boxes, weights = hog.detectMultiScale(
                image,
                winStride=(args.win_stride, args.win_stride),
                padding=(args.padding, args.padding),
                scale=args.scale,
                # finalThreshold 参数已删除，避免报错
                useMeanshiftGrouping=False
            )

            # 处理检测结果
            pred_boxes: List[Box] = []
            pred_scores: List[float] = []
            for (x, y, w, h), weight in zip(boxes, weights):
                score = float(weight)
                if score < args.score_thresh:
                    continue
                x1, y1, x2, y2 = clip_box((x, y, x + w, y + h), image.shape[1], image.shape[0])
                pred_boxes.append((x1, y1, x2, y2))
                pred_scores.append(score)

            # 非极大值抑制
            keep = non_max_suppression(pred_boxes, pred_scores, iou_thresh=args.nms_iou_thresh)
            final_boxes = [pred_boxes[i] for i in keep]
            final_scores = [pred_scores[i] for i in keep]

            pred_by_image[img_id] = list(zip(final_boxes, final_scores))

            # ===================== 可视化（绿框=GT，红框=预测） =====================
            vis = image.copy()
            vis = draw_boxes(vis, gt_boxes, color=(0, 255, 0), labels=["GT"] * len(gt_boxes))
            vis = draw_boxes(vis, final_boxes, color=(0, 0, 255), 
                           labels=[f"{s:.2f}" for s in final_scores])

            out_path = os.path.join(args.vis_dir, f"{img_id}_result.png")
            cv2.imwrite(out_path, vis)

            print(f"\r[进度] {idx:3d}/{len(xml_paths)} | {img_id} | GT:{len(gt_boxes):2d} Pred:{len(final_boxes):2d} ", end="")

        except Exception as e:
            print(f"\n[错误] 处理图片 {os.path.basename(xml_path)} 时发生异常:")
            print(traceback.format_exc())
            continue

    print("\n\n[✅ 检测阶段完成！] 结果已保存到文件夹:", args.vis_dir)

    # ===================== 评估 =====================
    if args.eval and gt_by_image:
        print("\n[开始计算评估指标 (Precision / Recall / AP) ...]")
        try:
            metrics = evaluate_detections(gt_by_image, pred_by_image, iou_thresh=args.iou_eval_thresh)
            print("\n===== 📊 评估结果 =====")
            for k, v in metrics.items():
                if isinstance(v, float):
                    print(f"{k:20s}: {v:.4f}")
                else:
                    print(f"{k:20s}: {v}")
            
            eval_path = os.path.join(args.vis_dir, "evaluation_result.txt")
            with open(eval_path, "w", encoding="utf-8") as f:
                f.write("===== HOG + SVM 行人检测评估结果 =====\n\n")
                for k, v in metrics.items():
                    f.write(f"{k}: {v}\n")
            print(f"评估报告已保存: {eval_path}")
        except Exception as e:
            print(f"[评估失败] {e}")

    print("\n程序正常结束！")


if __name__ == "__main__":
    main()