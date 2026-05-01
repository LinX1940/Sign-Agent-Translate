import os
import cv2
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.preprocessing import LabelEncoder
import joblib
import sys
import io

# 强制控制台输出 UTF-8（防中文乱码）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============== 配置 ==============
TRAIN_CSV = r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\label\train.csv"        # 你的原始标签 CSV
FRAME_DIR = "gesture_frames"                        # 帧图片文件夹
MODEL_PATH = "model/gesture_model.h5"
LABEL_MAP_PATH = "model/label_map.pkl"              # 存文字→索引映射
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

# ============== 1. 读取原始 CSV（Number → Chinese Sentences） ==============
print("读取 trains.csv...")
df_orig = pd.read_csv(TRAIN_CSV, encoding='utf-8')
# 只保留需要的列
df_orig = df_orig[["Number", "Chinese Sentences"]]
# 重命名更直观
df_orig.columns = ["video_name", "label_text"]
print(f"原始标签共 {len(df_orig)} 条")

# ============== 2. 构建帧级训练数据（每帧对应一句文字标签） ==============
print("构建帧-标签配对...")
frame_data = []
for _, row in df_orig.iterrows():
    vid = row["video_name"]  # 如 train-00001
    text = row["label_text"] # 如 "2023年高考到了。"
    # 找这个视频对应的所有帧
    for fname in os.listdir(FRAME_DIR):
        if fname.startswith(vid + "_f"):
            frame_path = os.path.join(FRAME_DIR, fname)
            frame_data.append({
                "frame_path": frame_path,
                "label_text": text
            })

df_frames = pd.DataFrame(frame_data)
print(f"有效训练帧：{len(df_frames)} 张")

# ============== 3. 文字标签 → 数字（训练必需，但映射保留文字） ==============
le = LabelEncoder()
df_frames["label_int"] = le.fit_transform(df_frames["label_text"])
num_classes = len(le.classes_)
# 保存映射：文字 → 数字（预测时用）
label_map = {cls: i for i, cls in enumerate(le.classes_)}
os.makedirs("model", exist_ok=True)
joblib.dump(label_map, LABEL_MAP_PATH)
print(f"共 {num_classes} 个文字类别，映射已保存")

# ============== 4. 加载图片和标签 ==============
images, labels = [], []
for _, row in df_frames.iterrows():
    try:
        img = load_img(row["frame_path"], target_size=IMG_SIZE)
        img_arr = img_to_array(img) / 255.0
        images.append(img_arr)
        labels.append(row["label_int"])
    except Exception as e:
        print(f"跳过损坏帧：{row['frame_path']} - {e}")

X = np.array(images)
y = tf.keras.utils.to_categorical(labels, num_classes)
print(f"输入数据形状：{X.shape}，标签：{y.shape}")

# ============== 5. 模型（输出层自动适配类别数） ==============
model = tf.keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(*IMG_SIZE,3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])
model.compile('adam', 'categorical_crossentropy', ['accuracy'])

# ============== 6. 训练 ==============
print(" 开始训练（文字标签版）...")
model.fit(X, y, batch_size=BATCH_SIZE, epochs=EPOCHS, validation_split=0.1)
model.save(MODEL_PATH)
print(f"模型已保存：{MODEL_PATH}")
print("标签映射（前5条）：")
for i, cls in enumerate(le.classes_[:5]):
    print(f"  {i} → {cls}")