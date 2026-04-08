import argparse
import os
import sys
import random
from typing import List, Tuple, Dict, Any
sys.stderr = open(os.devnull, 'w')
import cv2
import joblib
import numpy as np
import torch
from sklearn.svm import LinearSVC

from hog_svm_utils import (
    build_hog_descriptor,
    extract_hog_feature,
    iter_xml_files,
    list_image_by_filename,
    parse_voc_xml,
    set_seed,
    Box,
    clip_box,
    iou,
)
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

# ===================== GPU 设置 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 训练使用设备: {device} (HOG特征提取为CPU，Mining打分已GPU加速)")
# =====================================================


def sample_negative_window(
    image_shape: Tuple[int, int],
    gt_boxes: List[Box],
    sampled_sizes: List[Tuple[int, int]],
    img_idx: int,
    rng: random.Random,
    win_pad: int = 0,
) -> Box:
    """随机采样负样本窗口"""
    h, w = image_shape
    if sampled_sizes:
        sw, sh = rng.choice(sampled_sizes)
        sw = max(5, int(sw))
        sh = max(5, int(sh))
    else:
        sw, sh = 64, 128

    sw = min(sw + win_pad, w)
    sh = min(sh + win_pad, h)
    if sw >= w or sh >= h:
        sw = min(sw, w - 1)
        sh = min(sh, h - 1)

    x1 = rng.randint(0, max(0, w - sw - 1))
    y1 = rng.randint(0, max(0, h - sh - 1))
    return (x1, y1, x1 + sw, y1 + sh)


def mine_hard_negatives(
    image: np.ndarray,
    gt_boxes: List[Box],
    hog,
    svm,
    win_size: Tuple[int, int],
    scales: List[float],
    step: int = 8,
    score_thresh: float = -0.5,
    iou_thresh: float = 0.3,
    max_hard_per_image: int = 50
) -> List[np.ndarray]:
    """GPU加速的难负样本挖掘"""
    H, W = image.shape[:2]
    win_w, win_h = win_size
    hard_features: List[np.ndarray] = []

    svm_coef = torch.tensor(svm.coef_, dtype=torch.float32, device=device)
    svm_intercept = torch.tensor(svm.intercept_, dtype=torch.float32, device=device)

    for scale in scales:
        new_w = int(W * scale)
        new_h = int(H * scale)
        if new_w < win_w or new_h < win_h:
            continue

        scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        descriptors = hog.compute(scaled, winStride=(step, step))
        num_steps_y = ((new_h - win_h) // step) + 1
        num_steps_x = ((new_w - win_w) // step) + 1
        num_windows = num_steps_y * num_steps_x

        if num_windows == 0:
            continue

        descriptors = descriptors.reshape(num_windows, -1).astype(np.float32)

        # GPU 打分
        feat_tensor = torch.from_numpy(descriptors).to(device)
        scores = (feat_tensor @ svm_coef.T + svm_intercept).squeeze(-1)
        scores = scores.cpu().numpy()

        for i in range(num_windows):
            score = float(scores[i])
            if score < score_thresh:
                continue

            y_idx = i // num_steps_x
            x_idx = i % num_steps_x
            x = x_idx * step
            y = y_idx * step

            x1 = int(x / scale)
            y1 = int(y / scale)
            x2 = int((x + win_w) / scale)
            y2 = int((y + win_h) / scale)

            pred_box = clip_box((x1, y1, x2, y2), W, H)

            if gt_boxes and max((iou(pred_box, gt) for gt in gt_boxes), default=0) > iou_thresh:
                continue

            patch = scaled[y:y + win_h, x:x + win_w]
            feat = extract_hog_feature(patch, hog=hog, win_size=win_size)
            hard_features.append(feat)

            if len(hard_features) >= max_hard_per_image:
                return hard_features

    return hard_features


def main():
    parser = argparse.ArgumentParser(description="HOG + SVM 行人检测训练（带 Hard Negative Mining）")
    
    # 数据集与输出路径
    parser.add_argument("--train_img_dir", default="dataset/Train/JPEGImages", help="训练集图片文件夹路径")
    parser.add_argument("--train_anno_dir", default="dataset/Train/Annotations", help="训练集标注XML文件夹路径")
    parser.add_argument("--model_out", default="hog_svm_person.joblib", help="最终训练好的模型保存路径")
    parser.add_argument("--class_name", default="person", help="要训练检测的目标类别名称")

    # HOG 特征参数
    parser.add_argument("--win_w", type=int, default=64, help="HOG检测窗口宽度")
    parser.add_argument("--win_h", type=int, default=128, help="HOG检测窗口高度")
    parser.add_argument("--block_w", type=int, default=16, help="HOG块宽度")
    parser.add_argument("--block_h", type=int, default=16, help="HOG块高度（默认16）")
    parser.add_argument("--stride_w", type=int, default=8, help="HOG块滑动步长宽度")
    parser.add_argument("--stride_h", type=int, default=8, help="HOG块滑动步长高度")
    parser.add_argument("--cell_w", type=int, default=8, help="HOG单元宽度")
    parser.add_argument("--cell_h", type=int, default=8, help="HOG单元高度")
    parser.add_argument("--nbins", type=int, default=9, help="HOG梯度方向分箱数（默认9）")

    # 正负样本采样参数
    parser.add_argument("--pos_per_bbox", type=int, default=4, help="每个真实框提取的正样本数量")
    parser.add_argument("--neg_per_image", type=int, default=20, help="每张图随机采样的简单负样本数量")
    parser.add_argument("--neg_iou_thresh", type=float, default=0.05, help="简单负样本与真实框的最大允许IOU")
    parser.add_argument("--neg_max_tries", type=int, default=10000, help="单张图采样负样本的最大尝试次数")
    parser.add_argument("--min_bbox_size", type=int, default=30, help="过滤小于该尺寸的真实框")

    # 难负样本挖掘参数
    parser.add_argument("--mining_iterations", type=int, default=2, help="难负样本挖掘迭代次数")
    parser.add_argument("--mining_score_thresh", type=float, default=0.0, help="挖掘难负样本的SVM分数阈值")
    parser.add_argument("--mining_max_hard_per_image", type=int, default=7, help="每张图最多挖掘的难负样本数量")

    # 训练控制参数
    parser.add_argument("--max_images", type=int, default=-1, help="最多使用多少张图片训练，-1表示全部使用（调试用）")

    # SVM 训练参数
    parser.add_argument("--c", type=float, default=0.005, help="SVM惩罚系数C，值越大正则化越弱")
    parser.add_argument("--max_iter", type=int, default=20000, help="SVM最大迭代次数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，保证结果可复现（默认42）")

    args = parser.parse_args()

    set_seed(args.seed)
    rng = random.Random(args.seed)

    win_size = (args.win_w, args.win_h)
    hog, hog_params = build_hog_descriptor(
        win_size=win_size,
        block_size=(args.block_w, args.block_h),
        block_stride=(args.stride_w, args.stride_h),
        cell_size=(args.cell_w, args.cell_h),
        nbins=args.nbins,
    )

    scales_for_mining = [1.8,1.5,1.0, 0.8, 0.6,0.4]
    # scales_for_mining = [1.2,1.0, 0.8, 0.6, 0.4]
    svm = None

    print(f"[INFO] 开始训练，共 {args.mining_iterations} 次迭代 | 设备: {device}\n")

    for iteration in range(args.mining_iterations):
        print(f"\n=== 第 {iteration + 1} / {args.mining_iterations} 次迭代 ===")
        X_pos: List[np.ndarray] = []
        X_neg: List[np.ndarray] = []

        xml_paths = sorted(list(iter_xml_files(args.train_anno_dir)))
        if args.max_images > 0:
            xml_paths = xml_paths[:args.max_images]

        for xml_idx, xml_path in enumerate(xml_paths, 1):
            filename, gt_boxes = parse_voc_xml(xml_path, class_name=args.class_name, skip_difficult=True)
            img_path = list_image_by_filename(args.train_img_dir, filename)
            if img_path is None:
                continue
            image = cv2.imread(img_path)
            if image is None:
                continue

            H, W = image.shape[:2]

            gt_boxes = [b for b in gt_boxes 
                        if (b[2] - b[0]) >= args.min_bbox_size and (b[3] - b[1]) >= args.min_bbox_size]
            if not gt_boxes:
                continue

            # 正样本
            for (x1, y1, x2, y2) in gt_boxes:
                for _ in range(args.pos_per_bbox):
                    patch = image[y1:y2, x1:x2]
                    feat = extract_hog_feature(patch, hog=hog, win_size=win_size)
                    X_pos.append(feat)

            # 简单负样本
            sizes = [(max(5, b[2]-b[0]), max(5, b[3]-b[1])) for b in gt_boxes]
            neg_count = 0
            tries = 0
            while neg_count < args.neg_per_image and tries < args.neg_max_tries:
                tries += 1
                neg_box = sample_negative_window((H, W), gt_boxes, sizes, xml_idx, rng)
                neg_box = clip_box(neg_box, W, H)
                if neg_box[2] <= neg_box[0] + 1 or neg_box[3] <= neg_box[1] + 1:
                    continue
                if min(iou(neg_box, gt) for gt in gt_boxes) <= args.neg_iou_thresh:
                    patch = image[neg_box[1]:neg_box[3], neg_box[0]:neg_box[2]]
                    feat = extract_hog_feature(patch, hog=hog, win_size=win_size)
                    X_neg.append(feat)
                    neg_count += 1

            # Hard Negative Mining（从第2次迭代开始）
            if iteration > 0 and svm is not None:
                hard_feats = mine_hard_negatives(
                    image, gt_boxes, hog, svm, win_size, scales_for_mining,
                    step=8, score_thresh=args.mining_score_thresh,
                    iou_thresh=0.3, max_hard_per_image=args.mining_max_hard_per_image
                )
                X_neg.extend(hard_feats)

            print(f"\r[进度] {xml_idx}/{len(xml_paths)} | 正样本:{len(X_pos):>5} | 负样本:{len(X_neg):>6} | {filename}", end="")

        # 训练 SVM
        print(f"\n\n[迭代 {iteration+1}] 正样本: {len(X_pos)} | 负样本: {len(X_neg)} → 开始训练 SVM...")
        X = np.vstack(X_pos + X_neg).astype(np.float32)
        y = np.array([1] * len(X_pos) + [0] * len(X_neg), dtype=np.int32)

        perm = np.random.permutation(len(y))
        X = X[perm]
        y = y[perm]

        svm = LinearSVC(C=args.c, max_iter=args.max_iter, class_weight="balanced", tol=1e-4)
        svm.fit(X, y)

        if iteration < args.mining_iterations - 1:
            joblib.dump({
                "svm": svm,
                "hog_params": hog_params,
                "win_size": list(win_size),
                "class_name": args.class_name,
            }, f"hog_svm_person_iter{iteration+1}.joblib")

    # 保存最终模型
    model: Dict[str, Any] = {
        "svm": svm,
        "hog_params": hog_params,
        "win_size": list(win_size),
        "class_name": args.class_name,
    }
    joblib.dump(model, args.model_out)

    print("\n" + "="*70)
    print(f"[✅ 训练完成] 共进行 {args.mining_iterations} 次迭代")
    print(f"最终模型已保存至: {args.model_out}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()