import os
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import sys
import io

# 强制 UTF-8 输出
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============== 配置 ==============
TEST_CSV = "gesture_test.csv"              # 你的测试集 CSV
FRAME_DIR = "gesture_frames"               # 帧图片文件夹
MODEL_PATH = "model/gesture_model.h5"      # 训练好的模型
LABEL_MAP_PATH = "model/label_map.pkl"     # 句子↔索引映射
IMG_SIZE = (128, 128)

# ============== 1. 检查文件 ==============
if not os.path.exists(TEST_CSV):
    print(f"❌ 找不到 {TEST_CSV}，请先运行 split_test.py 生成测试集")
    exit(1)

# ============== 2. 加载模型和映射 ==============
print("🔄 加载模型和标签映射...")
model = tf.keras.models.load_model(MODEL_PATH)
label_map = joblib.load(LABEL_MAP_PATH)

# 统一转成 {索引: 句子} 格式（预测时用）
if isinstance(list(label_map.values())[0], int):
    reverse_map = {v: k for k, v in label_map.items()}
else:
    reverse_map = label_map

# ============== 3. 加载测试集 ==============
df = pd.read_csv(TEST_CSV)
file_paths = df.iloc[:, 0].astype(str).tolist()   # 第1列：图片路径
true_sentences = df.iloc[:, 1].astype(str).tolist() # 第2列：真实句子

# ============== 4. 预测函数 ==============
def predict_single_image(img_path):
    try:
        img = load_img(img_path, target_size=IMG_SIZE)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        pred = model.predict(img_array, verbose=0)
        pred_idx = np.argmax(pred, axis=1)[0]
        return reverse_map.get(pred_idx, f"未知类别_{pred_idx}")
    except Exception as e:
        print(f"⚠️ 预测失败: {img_path} - {e}")
        return "预测失败"

# ============== 5. 批量预测 ==============
y_pred_sentences = []
for i, path in enumerate(file_paths):
    # 构建完整路径（兼容正斜杠/反斜杠）
    full_path = os.path.join(FRAME_DIR, os.path.basename(path))
    if not os.path.exists(full_path):
        print(f"⚠️ 图片不存在: {full_path}")
        y_pred_sentences.append("图片不存在")
        continue
    pred_sentence = predict_single_image(full_path)
    y_pred_sentences.append(pred_sentence)

# ============== 6. 输出结果（防越界 + 无换行 f-string） ==============
print("\n" + "="*60)
print("🎯 预测结果：")
print("="*60)

for i, (fname, true_sentence, pred_sentence) in enumerate(zip(file_paths, true_sentences, y_pred_sentences)):
    print(f"文件名: {os.path.basename(fname)}")
    print(f"真实句子: {true_sentence}")
    print(f"预测句子: {pred_sentence}")
    print(f"是否正确: {'✅' if true_sentence == pred_sentence else '❌'}")
    print("-" * 60)

print("✅ 预测完成！")
# ============== 7. 计算准确率 ==============
correct_count = 0
total_count = min(len(true_sentences), len(y_pred_sentences))

for true, pred in zip(true_sentences[:total_count], y_pred_sentences[:total_count]):
    if true == pred:
        correct_count += 1

accuracy = correct_count / total_count if total_count > 0 else 0
print(f"\n📊 准确率: {accuracy:.2%} ({correct_count}/{total_count} 正确)")