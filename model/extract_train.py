import os
import cv2
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split

# ============== 配置 ==============
TRAIN_VIDEO_DIRS = [
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\train\A",
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\train\B",
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\train\C"
]
TEST_VIDEO_DIRS = [
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\test\A",
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\test\B",
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\test\C"
]
DEV_VIDEO_DIRS = [
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\dev\A",
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\dev\B",
    r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\video\dev\C"
]
LABEL_CSV = r"D:\onedrive\Desktop\bianyuan\last_wenjian\Dataset\label\train.csv"
OUT_TRAIN = "gesture_train.csv"
OUT_TEST = "gesture_test.csv"
FRAMES_PER_VIDEO = 10
IMG_SIZE = (128, 128)
TEST_RATIO = 0.2

# ============== 1. 打印配对：视频名 → 文字 ==============
print("📖 从 CSV 加载视频-文字配对...")
df = pd.read_csv(LABEL_CSV)
# 假设你的 CSV 列名是 'Number' 和 'Chinese Sentences'
pair_dict = dict(zip(df["Number"], df["Chinese Sentences"]))
for vid, text in pair_dict.items():
    print(f"✅ 已配对：{vid} → {text}")

# ============== 2. 提取帧 + 用文字做标签 ==============
os.makedirs("gesture_frames", exist_ok=True)
records = []

# 处理所有训练视频目录（A、B、C）
for video_dir in TRAIN_VIDEO_DIRS:
    if not os.path.exists(video_dir):
        print(f"⚠️ 目录不存在：{video_dir}")
        continue
    
    print(f"\n📁 处理目录：{video_dir}")
    for vid_name in os.listdir(video_dir):
        if not vid_name.lower().endswith(('.mp4', '.avi', '.mov')):
            continue

        # 去掉后缀，匹配 CSV 的 Number
        vid_key = os.path.splitext(vid_name)[0]
        if vid_key not in pair_dict:
            print(f"⚠️ 跳过：{vid_name} 不在 CSV 中")
            continue

        label_text = pair_dict[vid_key]  # 直接用文字作为标签
        video_path = os.path.join(video_dir, vid_name)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ 无法打开：{vid_name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total_frames // FRAMES_PER_VIDEO)

        for i in range(FRAMES_PER_VIDEO):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, IMG_SIZE)
            frame_path = os.path.join("gesture_frames", f"{vid_key}_f{i:02d}.jpg")
            cv2.imwrite(frame_path, frame)
            records.append({"frame_path": frame_path, "label": label_text})

        cap.release()
        print(f"✅ 已提取：{vid_name} → {label_text}")

# ============== 3. 保存数据集（标签是文字） ==============
if records:
    df_out = pd.DataFrame(records)
    train_df, test_df = train_test_split(
        df_out, test_size=TEST_RATIO, random_state=42
    )
    train_df.to_csv(OUT_TRAIN, index=False)
    test_df.to_csv(OUT_TEST, index=False)
    print(f"\n🎉 完成！训练集 {len(train_df)} 条，测试集 {len(test_df)} 条")
    print(f"📁 输出：{OUT_TRAIN}, {OUT_TEST}")
else:
    print("❌ 未提取到任何数据")