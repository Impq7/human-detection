import argparse
import os
import sys
import random
import warnings
from typing import List

sys.stderr = open(os.devnull, 'w')
import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC

from hog_svm_utils import (
    build_hog_descriptor,
    extract_hog_feature,
    set_seed,
)

import torch

# ===================== GPU 设置 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 训练使用设备: {device} (HOG特征提取为CPU，Mining打分已GPU加速)")
# =====================================================

warnings.filterwarnings("ignore", category=UserWarning)
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"


def mine_hard_negatives(
    image: np.ndarray,
    hog,
    svm,
    win_size: tuple,
    scales: List[float],
    step: int = 8,
    score_thresh: float = 0.0,
    max_hard_per_image: int = 10
) -> List[np.ndarray]:
    """GPU加速的难负样本挖掘（无GT框版本）"""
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
            if scores[i] < score_thresh:
                continue

            y_idx = i // num_steps_x
            x_idx = i % num_steps_x
            x = x_idx * step
            y = y_idx * step

            # 转换回原图坐标
            x1 = int(x / scale)
            y1 = int(y / scale)
            x2 = int((x + win_w) / scale)
            y2 = int((y + win_h) / scale)

            # 裁剪
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)

            if x2 - x1 < win_w // 2 or y2 - y1 < win_h // 2:
                continue

            patch = image[y1:y2, x1:x2]
            if patch.shape[0] < 32 or patch.shape[1] < 32:
                continue

            feat = extract_hog_feature(patch, hog=hog, win_size=win_size)
            hard_features.append(feat)

            if len(hard_features) >= max_hard_per_image:
                return hard_features

    return hard_features


def main():
    parser = argparse.ArgumentParser(description="HOG + SVM 行人检测训练（使用正负样本文件夹）")

    # 数据集路径
    parser.add_argument("--pos_dir", default="dataset/Train/pos_person", 
                        help="正样本（含行人）图片文件夹")
    parser.add_argument("--neg_dir", default="dataset/Train/neg_person", 
                        help="负样本（不含行人）图片文件夹")
    parser.add_argument("--model_out", default="hog_svm_person2.joblib", 
                        help="最终模型保存路径")

    # HOG 参数
    parser.add_argument("--win_w", type=int, default=64, help="HOG窗口宽度")
    parser.add_argument("--win_h", type=int, default=128, help="HOG窗口高度")
    parser.add_argument("--block_w", type=int, default=16)
    parser.add_argument("--block_h", type=int, default=16)
    parser.add_argument("--stride_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=8)
    parser.add_argument("--cell_w", type=int, default=8)
    parser.add_argument("--cell_h", type=int, default=8)
    parser.add_argument("--nbins", type=int, default=9)

    # 训练参数
    parser.add_argument("--pos_per_image", type=int, default=1, 
                        help="每张正样本图片提取的正样本数量（可做轻微随机裁剪）")
    parser.add_argument("--neg_per_image", type=int, default=15, 
                        help="每张负样本图片提取的初始负样本数量")
    parser.add_argument("--mining_iterations", type=int, default=3, 
                        help="难负样本挖掘迭代次数")
    parser.add_argument("--mining_score_thresh", type=float, default=0.0, 
                        help="挖掘难负样本的分数阈值")
    parser.add_argument("--mining_max_hard_per_image", type=int, default=8, 
                        help="每张负样本图最多挖掘的难负样本数")

    parser.add_argument("--c", type=float, default=0.005, help="SVM C 参数")
    parser.add_argument("--max_iter", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_images", type=int, default=-1, help="最多使用多少张图片（调试用）")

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

    # 挖掘时使用的多尺度
    # scales_for_mining = [1.8, 1.5, 1.2, 1.0, 0.8, 0.6, 0.4]
    scales_for_mining = [1.2, 1.1, 1.0, 0.8, 0.6]

    svm = None
    print(f"[INFO] 开始训练，共 {args.mining_iterations} 次迭代 | 设备: {device}\n")

    for iteration in range(args.mining_iterations):
        print(f"\n=== 第 {iteration + 1} / {args.mining_iterations} 次迭代 ===")

        X_pos: List[np.ndarray] = []
        X_neg: List[np.ndarray] = []

        # ==================== 读取正样本 ====================
        pos_images = [f for f in os.listdir(args.pos_dir) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if args.max_images > 0:
            pos_images = pos_images[:args.max_images]

        print(f"找到正样本图片: {len(pos_images)} 张")
        for idx, fname in enumerate(pos_images, 1):
            img_path = os.path.join(args.pos_dir, fname)
            image = cv2.imread(img_path)
            if image is None:
                continue

            # 从正样本图片中提取多个正样本（可轻微随机偏移）
            h, w = image.shape[:2]
            for _ in range(args.pos_per_image):
                # 可以在这里加入轻微随机裁剪（可选）
                patch = image.copy()
                feat = extract_hog_feature(patch, hog=hog, win_size=win_size)
                if feat is not None:
                    X_pos.append(feat)

            print(f"\r[正样本进度] {idx}/{len(pos_images)} | 正样本数量: {len(X_pos)}", end="")

        # ==================== 读取负样本 ====================
        neg_images = [f for f in os.listdir(args.neg_dir) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if args.max_images > 0 and len(neg_images) > args.max_images:
            neg_images = neg_images[:args.max_images]

        print(f"\n找到负样本图片: {len(neg_images)} 张")

        for idx, fname in enumerate(neg_images, 1):
            img_path = os.path.join(args.neg_dir, fname)
            image = cv2.imread(img_path)
            if image is None:
                continue

            # 简单负样本：直接对整张图片提取HOG（或分多个窗口，这里简化成整图）
            feat = extract_hog_feature(image, hog=hog, win_size=win_size)
            if feat is not None:
                X_neg.append(feat)

            # 如果想从一张负样本图中提取多个窗口，可以在这里扩展
            # 当前为了简单，先按一张图一个特征

            print(f"\r[负样本进度] {idx}/{len(neg_images)} | 负样本数量: {len(X_neg)}", end="")

            # 第2次及以后迭代进行 Hard Negative Mining
            if iteration > 0 and svm is not None:
                hard_feats = mine_hard_negatives(
                    image, hog, svm, win_size, scales_for_mining,
                    step=8,
                    score_thresh=args.mining_score_thresh,
                    max_hard_per_image=args.mining_max_hard_per_image
                )
                X_neg.extend(hard_feats)

              # ==================== 训练 SVM ====================
        print(f"\n\n[迭代 {iteration+1}] 正样本: {len(X_pos)} | 负样本: {len(X_neg)} → 开始训练 SVM...")

        if len(X_pos) == 0 or len(X_neg) == 0:
            print("[ERROR] 正样本或负样本为空，无法训练！")
            sys.exit(1)

        X = np.vstack(X_pos + X_neg).astype(np.float32)
        y = np.array([1] * len(X_pos) + [0] * len(X_neg), dtype=np.int32)

        # 打乱数据
        perm = np.random.permutation(len(y))
        X = X[perm]
        y = y[perm]

        print(f"   数据形状: X={X.shape}, y={y.shape} | C={args.c}, max_iter={args.max_iter}")

        # 根据样本数和特征维度自动决定 dual 参数
        n_samples, n_features = X.shape
        dual = n_samples < n_features   # 当样本数 < 特征数时推荐使用 dual=True

        print(f"   使用 dual={'True' if dual else 'False'}  (样本:{n_samples} < 特征:{n_features})")

        svm = LinearSVC(
            C=args.c,
            max_iter=args.max_iter,
            class_weight="balanced",
            tol=1e-4,
            dual=dual,                    # ← 修正这里
            verbose=1,                    # 显示训练过程
            random_state=args.seed
        )

        try:
            svm.fit(X, y)
            print(f"   ✓ SVM 训练完成！实际迭代次数: {svm.n_iter_ if hasattr(svm, 'n_iter_') else '未知'}")
        except Exception as e:
            print(f"[ERROR] SVM fit 过程中发生异常: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # 保存最终模型
    model = {
        "svm": svm,
        "hog_params": hog_params,
        "win_size": list(win_size),
        "class_name": "person",
    }
    joblib.dump(model, args.model_out)

    print("\n" + "="*70)
    print(f"[✅ 训练完成] 共进行 {args.mining_iterations} 次迭代")
    print(f"最终模型已保存至: {args.model_out}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()