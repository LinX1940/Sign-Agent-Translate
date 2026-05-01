#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手语识别推理模块 - 基于训练好的 CNN 模型进行真实推理

功能：
1. 加载训练好的 gesture_model.h5
2. 从 gesture_train.csv 构建标签映射（替代 label_map.pkl）
3. 支持单帧预测和视频帧序列预测（多数投票）
4. 视频帧预处理：resize 128x128 + 归一化

用法：
    from sign_inference import SignInference
    
    infer = SignInference()
    
    # 单张图片预测
    text = infer.predict_frame(image_array)  # numpy RGB array
    
    # 视频帧列表预测（多数投票）
    text = infer.predict_video(frames_list)   # list of numpy RGB arrays
"""

import os
import sys
import csv
import cv2
import numpy as np
import io

# 强制 UTF-8 输出
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============== 路径配置 ==============
# 模型文件路径
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # 上级目录
    "Model Construction Source Code", "model", "gesture_model.h5"
)

# 标签CSV路径（用于构建类别→文字映射）
TRAIN_CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Model Construction Source Code", "model", "gesture_train.csv"
)

# 图像尺寸（必须与训练时一致）
IMG_SIZE = (128, 128)


class SignInference:
    """手语识别推理器 - 基于 CNN 模型"""

    def __init__(self, model_path=None, csv_path=None):
        """
        初始化推理器
        
        Args:
            model_path: 模型 .h5 文件路径，默认自动查找
            csv_path: 训练集 CSV 路径，用于构建标签映射
        """
        self.model_path = model_path or MODEL_PATH
        self.csv_path = csv_path or TRAIN_CSV_PATH
        self.model = None
        self.label_map = None      # {index: text} 预测索引→中文句子
        self.reverse_label_map = None  # {text: index} 中文句子→索引
        self.num_classes = 0
        self._loaded = False

    def load(self):
        """加载模型和标签映射（懒加载，首次调用 predict 时自动触发）"""
        if self._loaded:
            return True

        # 1. 加载模型
        print(f"[SignInference] 正在加载模型: {os.path.basename(self.model_path)}")
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(self.model_path)
            output_shape = self.model.output_shape
            print(f"[SignInference] 模型加载成功，输出形状: {output_shape}")
            
            # 从输出层推断类别数
            if isinstance(output_shape, list):
                self.num_classes = output_shape[0][-1]
            else:
                self.num_classes = output_shape[-1]
        except ImportError:
            print("[SignInference] 错误：未安装 TensorFlow，请执行 pip install tensorflow")
            return False
        except Exception as e:
            print(f"[SignInference] 模型加载失败: {e}")
            return False

        # 2. 从 CSV 构建标签映射
        print(f"[SignInference] 正在从 CSV 构建标签映射...")
        try:
            self._build_label_map_from_csv()
            print(f"[SignInference] 标签映射构建完成，共 {self.num_classes} 个类别")
        except Exception as e:
            print(f"[SignInference] 标签映射构建失败: {e}")
            return False

        self._loaded = True
        return True

    def _build_label_map_from_csv(self):
        """从训练集 CSV 提取所有唯一文字标签，建立有序映射"""
        unique_labels = []
        seen = set()

        with open(self.csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                label_text = row.get('label', '').strip()
                if label_text and label_text not in seen:
                    unique_labels.append(label_text)
                    seen.add(label_text)

        # 如果 CSV 类别数和模型输出不匹配，给出警告
        if len(unique_labels) != self.num_classes:
            print(f"[SignInference] ⚠️ CSV 标签数({len(unique_labels)}) 与模型输出类数({self.num_classes})不一致")
            print(f"[SignInference] 将以模型输出类数({self.num_classes})为准")

        # 截断或补齐到 num_classes
        if len(unique_labels) > self.num_classes:
            unique_labels = unique_labels[:self.num_classes]
        while len(unique_labels) < self.num_classes:
            unique_labels.append(f"未知类别_{len(unique_labels)}")

        # 构建 {索引: 文字} 映射
        self.label_map = {i: text for i, text in enumerate(unique_labels)}
        self.reverse_label_map = {text: i for i, text in enumerate(unique_labels)}

    def preprocess_frame(self, frame):
        """
        预处理单帧图像为模型输入格式
        
        Args:
            frame: RGB 格式的 numpy 数组 (H, W, 3)，值域 0-255
            
        Returns:
            numpy array: (1, 128, 128, 3)，值域 0-1
        """
        # BGR → RGB（如果是 OpenCV 读取的）
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            # 尝试判断是否是 BGR（OpenCV 默认），简单处理：直接 resize
            pass

        # Resize 到目标尺寸
        img = cv2.resize(frame, IMG_SIZE)

        # 归一化到 [0, 1]
        img = img.astype(np.float32) / 255.0

        # 扩展 batch 维度
        img = np.expand_dims(img, axis=0)

        return img

    def predict_frame(self, frame):
        """
        预测单帧图像的手语文字
        
        Args:
            frame: RGB numpy array (H, W, 3), 值域 0-255
            
        Returns:
            str: 识别出的中文句子
        """
        if not self._loaded:
            if not self.load():
                return "模型加载失败"

        try:
            # 预处理
            x = self.preprocess_frame(frame)

            # 推理
            pred = self.model.predict(x, verbose=0)

            # 取最大概率的类别
            pred_idx = int(np.argmax(pred, axis=1)[0])
            confidence = float(np.max(pred, axis=1)[0])

            result_text = self.label_map.get(pred_idx, f"未知类别_{pred_idx}")
            print(f"[SignInference] 预测结果: [{confidence:.2%}] {result_text}")

            return result_text

        except Exception as e:
            print(f"[SignInference] 预测出错: {e}")
            return f"预测错误: {e}"

    def predict_video(self, frames, sample_rate=10):
        """
        对视频帧序列进行手语识别（采样 + 多数投票）
        
        Args:
            frames: 视频帧列表 [numpy_array, ...]，每帧是 RGB (H, W, 3)
            sample_rate: 采样间隔，每隔多少帧取一帧进行预测
            
        Returns:
            str: 通过多数投票确定的最可能手语文本
        """
        if not self._loaded:
            if not self.load():
                return "模型加载失败"

        if not frames:
            return "无视频帧数据"

        try:
            # 采样帧（均匀采样，避免相邻帧重复）
            total_frames = len(frames)
            if total_frames <= sample_rate:
                sampled_indices = range(total_frames)
            else:
                step = max(1, total_frames // sample_rate)
                sampled_indices = range(0, total_frames, step)[:sample_rate]

            # 批量预测
            predictions = []
            for idx in sampled_indices:
                frame = frames[idx]
                x = self.preprocess_frame(frame)
                pred = self.model.predict(x, verbose=0)
                pred_idx = int(np.argmax(pred, axis=1)[0])
                predictions.append(pred_idx)

            # 多数投票
            from collections import Counter
            vote_result = Counter(predictions)
            winner_idx, vote_count = vote_result.most_common(1)[0]

            result_text = self.label_map.get(winner_idx, f"未知类别_{winner_idx}")
            confidence = vote_count / len(predictions)

            print(f"[SignInference] 视频预测完成: {len(predictions)}帧投票, "
                  f"胜出类别={winner_idx}, 票数={vote_count}/{len(predictions)}, "
                  f"置信度={confidence:.2%}, 结果=\"{result_text}\"")

            return result_text

        except Exception as e:
            print(f"[SignInference] 视频预测出错: {e}")
            return f"视频预测错误: {e}"


# ==================== 快速测试入口 ====================
if __name__ == "__main__":
    print("=== 手语识别推理模块测试 ===")
    
    infer = SignInference()
    if not infer.load():
        print("初始化失败，退出")
        sys.exit(1)
    
    print(f"\n模型信息:")
    print(f"  类别数: {infer.num_classes}")
    print(f"  前5个类别:")
    for i in range(min(5, infer.num_classes)):
        print(f"    {i} → {infer.label_map[i]}")
    
    # 用随机图像测试推理流程
    import random
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = infer.predict_frame(test_img)
    print(f"\n测试结果: {result}")
