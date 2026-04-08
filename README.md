# HOG + SVM 行人检测 - 自行训练方案

## 项目说明

本项目为**内容安全实验一**的 HOG + SVM 行人检测自行训练部分，包含**方案一**（从原始数据集提取特征自行训练）和**方案二**（使用已处理好的正负样本训练）两个训练流程。

最终实验发现：自行训练的 SVM 模型效果不如 OpenCV 内置预训练权重理想，但通过该过程可以深入理解 HOG 特征提取、正负样本构造、Hard Negative Mining 以及 SVM 参数调优的全流程。

## 目录结构

HOG_SVM_Train/  
├── dataset/ # INRIA Person 原始数据集，方案一使用  
│ ├── Train/  
│ │ ├── JPEGImages/  
│ │ └── Annotations/  
│ └── Test/  
│ ├── JPEGImages/  
│ └── Annotations/  
├── dataset2/ # INRIA Person 带正负样本数据集，方案二使用  
│ ├── Train/  
│ │ ├── pos/ # 正样本图像  
│ │ └── neg/ # 负样本图像  
│ └── Test/  
│ ├── JPEGImages/  
│ └── Annotations/  
├── hog_svm_train.py # 方案一训练脚本  
├── hog_svm_train2.py # 方案二训练脚本  
├── hog_svm_person.joblib # 训练好的模型  
├── hog_svm_detect_gpu.py # 测试检测脚本（支持 GPU batch 推理）  
├── outputs_vis/ # 检测可视化结果  
└── README.md

## 实验方案对比

| 方案                   | 训练方式                               | 主要特点                   | 最终效果                     |
| ---------------------- | -------------------------------------- | -------------------------- | ---------------------------- |
| **方案一**             | 从原始 INRIA 数据集提取 HOG 特征后训练 | 完全自定义流程，可控性强   | 效果一般，误检较多           |
| **方案二**             | 使用已处理好的正负样本特征训练         | 省去特征提取步骤，训练更快 | 较方案一有所提升，但仍不理想 |
| **方案三**（最终采用） | 加载 OpenCV 内置预训练 SVM             | 无需训练，直接使用         | 相对最好，但仍效果不佳       |

## 主要问题与优化尝试

- **初始问题**：预测框过多、预测框过小、SVM 分数虚高、误检严重
- **优化措施**：
  - 调整检测参数（`win_stride`、`scale`、`padding`）
  - 引入 **Hard Negative Mining**
  - 调整正负样本比例（`--neg_per_image 30~50`，`--pos_per_bbox 3~5`）
  - 减少小尺度检测（scale 从 1.05 调整为较大尺度组合）
  - 多次重新训练 SVM

尽管进行了大量参数调优，自行训练的模型准确率仍低于预期，最终选择使用 OpenCV 内置预训练权重作为主要检测方案。

## 使用方法

### 训练

```bash
python hog_svm_train.py --model_out hog_svm_person.joblib
```

### 检测

```bash
python hog_svm_detect.py --model hog_svm_person.joblib --eval
```

可视化输出到：
`outputs_vis/*_pred.png`
