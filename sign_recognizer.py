#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手语识别模块 - 实时摄像头手语识别（含动作检测）

完整流程：
1. 摄像头持续采集帧 → 维护最近10秒的滑动窗口
2. 帧差法检测是否有手部动作（判断是否在做手语）
3. 检测到手语动作 → 提取动作片段 → 送SignCL模型推理
4. 推理完成 → callback 返回中文翻译结果

用法：
    recognizer = SignRecognizer(model_dir="D:/my_sign_model")
    recognizer.init_model()
    recognizer.start_camera(callback, window_seconds=10)
"""

import os
import sys
import time
import threading
import collections
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF
from transformers import MBartForConditionalGeneration, MBartTokenizer
from pathlib import Path

# ============================================================
#  SignCL 模型定义（与 inference.py 一致）
# ============================================================

import torchvision
import torch.nn as nn


def make_resnet(name='resnet18'):
    if name == 'resnet18':
        model = torchvision.models.resnet18(pretrained=True)
    inchannel = model.fc.in_features
    model.fc = nn.Identity()
    return model


class resnet(nn.Module):
    def __init__(self):
        super(resnet, self).__init__()
        self.resnet = make_resnet(name='resnet18')

    def forward(self, x, lengths):
        x = self.resnet(x)
        x_batch = []
        start = 0
        for length in lengths:
            end = start + length
            x_batch.append(x[start:end])
            start = end
        x = torch.nn.utils.rnn.pad_sequence(x_batch, padding_value=0, batch_first=True)
        return x


class TemporalConv(nn.Module):
    def __init__(self, input_size, hidden_size, conv_type=2):
        super(TemporalConv, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        if conv_type == 2:
            self.kernel_size = ['K5', "P2", 'K5', "P2"]
        modules = []
        for layer_idx, ks in enumerate(self.kernel_size):
            input_sz = self.input_size if layer_idx == 0 else self.hidden_size
            if ks[0] == 'P':
                modules.append(nn.MaxPool1d(kernel_size=int(ks[1]), ceil_mode=False))
            elif ks[0] == 'K':
                modules.append(
                    nn.Conv1d(input_sz, self.hidden_size, kernel_size=int(ks[1]), stride=1, padding=0)
                )
                modules.append(nn.BatchNorm1d(self.hidden_size))
                modules.append(nn.ReLU(inplace=True))
        self.temporal_conv = nn.Sequential(*modules)

    def forward(self, x):
        x = self.temporal_conv(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class FeatureExtracter(nn.Module):
    def __init__(self):
        super(FeatureExtracter, self).__init__()
        self.conv_2d = resnet()
        self.conv_1d = TemporalConv(input_size=512, hidden_size=1024, conv_type=2)

    def forward(self, src, src_length_batch):
        images = self.conv_2d(src, src_length_batch)
        src = self.conv_1d(images)
        return src, images


class V_encoder(nn.Module):
    def __init__(self, emb_size=1024, feature_size=1024):
        super(V_encoder, self).__init__()
        self.src_emb = nn.Linear(feature_size, emb_size)
        modules = []
        modules.append(nn.BatchNorm1d(emb_size))
        modules.append(nn.ReLU(inplace=True))
        self.bn_ac = nn.Sequential(*modules)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, src):
        src = self.src_emb(src)
        src = self.bn_ac(src.permute(0, 2, 1)).permute(0, 2, 1)
        return src


import math
from einops import repeat


class gloss_free_model(nn.Module):
    def __init__(self, config, embed_dim=1024):
        super(gloss_free_model, self).__init__()
        self.config = config
        self.backbone = FeatureExtracter()
        self.mbart = MBartForConditionalGeneration.from_pretrained(
            config['model']['transformer'],
            ignore_mismatched_sizes=True,
            config=Path(config['model']['transformer'])/'LLMD_config.json'
        )
        if config['model'].get('sign_proj', True):
            self.sign_emb = V_encoder(emb_size=embed_dim, feature_size=embed_dim)
            self.embed_scale = math.sqrt(embed_dim) if config['training'].get('scale_embedding', False) else 1.0
        else:
            self.sign_emb = nn.Identity()
            self.embed_scale = 1.0

    def share_forward(self, src_input):
        device = next(self.parameters()).device
        frames_feature, image_feats = self.backbone(
            src_input['input_ids'].to(device),
            src_input['src_length_batch']
        )
        attention_mask = src_input['attention_mask']
        inputs_embeds = self.sign_emb(frames_feature)
        inputs_embeds = self.embed_scale * inputs_embeds
        return inputs_embeds, attention_mask.to(device), image_feats

    def generate(self, src_input, max_new_tokens=150, num_beams=4, decoder_start_token_id=250020):
        inputs_embeds, attention_mask, frames_feature = self.share_forward(src_input)
        out = self.mbart.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            decoder_start_token_id=decoder_start_token_id
        )
        return out


# ============================================================
#  视频预处理（与训练时 collate_fn 完全一致）
# ============================================================

def preprocess_frames(raw_frames, target_size=224, resize=256):
    """原始RGB帧列表 -> 预处理后的tensor（含padding）"""
    n_raw = len(raw_frames)
    if n_raw == 0:
        return None, None

    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    processed = []
    for img in raw_frames:
        pil_img = Image.fromarray(img)
        pil_img = pil_img.resize((resize, resize), Image.BILINEAR)
        pil_img = TF.center_crop(pil_img, (target_size, target_size))
        tensor = data_transform(pil_img)
        processed.append(tensor)

    frames = torch.stack(processed)

    # collate_fn padding: 左补8帧 + 右补齐到4的倍数+16
    left_pad = 8
    right_pad = int(np.ceil(n_raw / 4.0)) * 4 - n_raw + 8
    max_len = n_raw + left_pad + right_pad

    padded = torch.cat([
        frames[0:1].expand(left_pad, -1, -1, -1),
        frames,
        frames[-1:].expand(max_len - n_raw - left_pad, -1, -1, -1),
    ], dim=0)

    video_length = int(np.ceil(n_raw / 4.0)) * 4 + 16
    final_frames = padded[:video_length]

    return final_frames, n_raw


def build_src_input(frames):
    """构建模型输入字典"""
    n_frames = frames.shape[0]
    tc_len = int(((n_frames - 5 + 1) // 2 - 5 + 1) // 2)
    tc_len = max(tc_len, 1)
    attention_mask = torch.ones(1, tc_len, dtype=torch.long)
    return {
        'input_ids': frames,
        'src_length_batch': [n_frames],
        'attention_mask': attention_mask
    }


# ============================================================
#  手语动作检测器（基于帧差法，轻量级）
# ============================================================

class MotionDetector:
    """
    帧差法运动检测器
    
    原理：连续帧之间计算像素差异，超过阈值则判定为有动作。
    用滑动窗口内的平均运动量来判断是否在手语表达中。
    """

    def __init__(self,
                 diff_threshold=15,      # 单像素差异阈值（0-255）
                 motion_ratio_threshold=0.02,  # 运动像素占比阈值（2%以上算有动作）
                 active_ratio_threshold=0.25,   # 窗口内活跃帧占比（25%以上算在做手语）
                 min_active_frames=10,     # 最少需要多少帧是"活跃的"
                 history_window=30):       # 最近30帧的运动量历史
        self.diff_threshold = diff_threshold
        self.motion_ratio_threshold = motion_ratio_threshold
        self.active_ratio_threshold = active_ratio_threshold
        self.min_active_frames = min_active_frames
        # 运动量环形缓冲区
        self.motion_history = collections.deque(maxlen=history_window)
        self.prev_gray = None

    def reset(self):
        """重置检测状态"""
        self.motion_history.clear()
        self.prev_gray = None

    def detect_frame(self, frame_bgr):
        """
        检测单帧是否有运动
        
        Args:
            frame_bgr: BGR格式的numpy数组
            
        Returns:
            tuple: (is_active: bool, motion_ratio: float)
                   is_active 表示这一帧是否检测到显著运动
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_gray is None:
            self.prev_gray = gray
            return False, 0.0

        # 计算帧差
        frame_diff = cv2.absdiff(self.prev_gray, gray)
        _, thresh = cv2.threshold(frame_diff, self.diff_threshold, 255, cv2.THRESH_BINARY)

        # 统计运动像素占比
        motion_pixels = np.count_nonzero(thresh)
        total_pixels = thresh.shape[0] * thresh.shape[1]
        motion_ratio = motion_pixels / total_pixels

        is_active = motion_ratio > self.motion_ratio_threshold

        # 更新历史
        self.motion_history.append(is_active)
        self.prev_gray = gray

        return is_active, motion_ratio

    def is_signing(self):
        """
        判断当前是否正在打手语（基于滑动窗口统计）
        
        Returns:
            bool: True表示检测到手语动作
        """
        if len(self.motion_history) < self.min_active_frames:
            return False

        active_count = sum(self.motion_history)
        active_ratio = active_count / len(self.motion_history)

        return active_ratio >= self.active_ratio_threshold and active_count >= self.min_active_frames

    def get_motion_status(self):
        """获取当前运动状态的摘要信息"""
        if not self.motion_history:
            return {"active": False, "ratio": 0.0, "total": 0, "active_count": 0}
        active_count = sum(self.motion_history)
        total = len(self.motion_history)
        return {
            "active": self.is_signing(),
            "ratio": active_count / total if total > 0 else 0,
            "total": total,
            "active_count": active_count
        }


# ============================================================
#  手语识别器主类
# ============================================================

class SignRecognizer:
    """
    手语识别器 - 完整版（含动作检测 + SignCL模型推理）

    流程：
    1. 摄像头采集帧 → 存入10秒滑动窗口
    2. MotionDetector 逐帧检测运动量
    3. 检测到手语 → 从窗口提取连续动作片段 → 送模型推理
    4. 结果通过 callback 返回
    """

    def __init__(self, model_dir=None):
        self.model_dir = model_dir or "D:/my_sign_model"
        self.model = None
        self.tokenizer = None
        self.device = None
        self.is_loaded = False
        self._lock = threading.Lock()

        # 摄像头相关
        self._camera_thread = None
        self._stop_camera = False
        self._callback = None

        # 10秒滑动窗口
        self.window_seconds = 10.0
        self.frame_buffer = []           # 存储最近N秒的 (timestamp, bgr_frame) 元组
        self.fps = 30.0                  # 估计fps

        # 动作检测
        self.detector = MotionDetector()

        # 手语片段记录（用于提取连续的动作区间）
        self.signing_state = False       # 当前是否在打手语
        self.sign_start_idx = 0          # 手语开始的buffer索引
        self.last_infer_time = 0         # 上次推理时间（防止频繁推理）
        self.min_infer_interval = 4.0    # 两次推理最少间隔秒数

        # 配置
        self.config = {
            'model': {
                'transformer': os.path.join(self.model_dir, 'CharBased', 'MBart_trimmed'),
                'visual_encoder': os.path.join(self.model_dir, 'CharBased', 'mytran'),
                'sign_proj': True
            },
            'training': {'scale_embedding': False}
        }

    def init_model(self):
        """加载SignCL模型和tokenizer（耗时操作）"""
        if self.is_loaded:
            return True
        try:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            old_cwd = os.getcwd()
            os.chdir(self.model_dir)

            print("[SignRecognizer] Loading SignCL model structure...")
            self.model = gloss_free_model(self.config)

            ckpt_path = os.path.join(self.model_dir, '0309_GF_csl_vlp2_char_LLMD_CL', 'best_checkpoint.pth')
            print(f"[SignRecognizer] Loading checkpoint: {ckpt_path}")
            raw_ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            checkpoint = raw_ckpt.get('model', raw_ckpt)

            result = self.model.load_state_dict(checkpoint, strict=False)
            if result.missing_keys:
                print(f"[SignRecognizer] WARNING: {len(result.missing_keys)} missing keys")
            if result.unexpected_keys:
                print(f"[SignRecognizer] WARNING: {len(result.unexpected_keys)} unexpected keys")

            self.model.to(self.device)
            self.model.eval()

            tok_path = os.path.join(self.model_dir, 'CharBased', 'MBart_trimmed')
            self.tokenizer = MBartTokenizer.from_pretrained(tok_path)

            self.is_loaded = True
            os.chdir(old_cwd)
            print(f"[SignRecognizer] Model loaded on {self.device}")
            return True
        except Exception as e:
            print(f"[SignRecognizer] Init failed: {e}")
            import traceback; traceback.print_exc()
            try:
                os.chdir(old_cwd)
            except Exception:
                pass
            return False

    def start_camera(self, callback, camera_index=0, window_seconds=10):
        """
        启动实时摄像头识别线程
        
        Args:
            callback: 结果回调。
                      - 新版: callback(text: str, status_dict: dict)
                      - 旧版(单参数): callback(frame: np.ndarray) 
            camera_index: 摄像头索引
            window_seconds: 滑动窗口长度（秒），默认10
        """
        # 不再强制要求模型加载——可以先开摄像头显示画面
        # 模型会在需要推理时按需加载
        if not self.is_loaded:
            print("[SignRecognizer] Camera starting without model (preview mode)")

        self._callback = callback
        self.window_seconds = window_seconds
        self._stop_camera = False
        self.frame_buffer.clear()
        self.detector.reset()
        self.signing_state = False
        self.last_infer_time = 0

        self._camera_thread = threading.Thread(
            target=self._camera_loop,
            args=(camera_index,),
            daemon=True
        )
        self._camera_thread.start()
        print(f"[SignRecognizer] Camera started (window={window_seconds}s)")
        return True

    def stop_camera(self):
        """停止摄像头"""
        self._stop_camera = True
        if self._camera_thread and self._camera_thread.is_alive():
            self._camera_thread.join(timeout=5)
        print("[SignRecognizer] Camera stopped")

    def _camera_loop(self, camera_index):
        """主摄像头循环：采集帧 → 检测运动 → 判断手语 → 推理"""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("[SignRecognizer] Cannot open camera")
            return

        try:
            while not self._stop_camera:
                ret, frame_bgr = cap.read()
                if not ret:
                    time.sleep(0.03)
                    continue

                now = time.time()

                # 1. 存入滑动窗口（保留最近 window_seconds 秒的帧）
                rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                self.frame_buffer.append((now, frame_bgr.copy(), rgb_frame.copy()))

                # 裁剪：只保留最近 window_seconds 的帧
                cutoff = now - self.window_seconds
                while self.frame_buffer and self.frame_buffer[0][0] < cutoff:
                    self.frame_buffer.pop(0)

                # 2. 动作检测
                is_active, motion_ratio = self.detector.detect_frame(frame_bgr)
                is_signing_now = self.detector.is_signing()

                # 3. 状态机：检测手语的开始和结束
                current_idx = len(self.frame_buffer) - 1

                if is_signing_now and not self.signing_state:
                    # === 手语开始 ===
                    self.signing_state = True
                    self.sign_start_idx = max(0, current_idx - 5)  # 往前多取几帧
                    print(f"[SignDetector] ✋ 手语开始! (motion={motion_ratio:.4f})")

                elif not is_signing_now and self.signing_state:
                    # === 手语结束 → 提取片段并推理 ===
                    self.signing_state = False
                    sign_end_idx = current_idx
                    segment_duration = now - self.frame_buffer[self.sign_start_idx][0]

                    # 片段太短就忽略（<0.5秒可能是误检）
                    if segment_duration >= 0.5 and (sign_end_idx - self.sign_start_idx) >= 5:
                        print(f"[SignDetector] 🛑 手语结束! 片段: {sign_end_idx - self.sign_start_idx}帧, "
                              f"持续{segment_duration:.1f}秒")
                        self._extract_and_infer(self.sign_start_idx, sign_end_idx)
                    else:
                        print(f"[SignDetector] ⏭️ 忽略过短片段 ({segment_duration:.1f}s)")

                # 4. 定时状态回调（兼容单参数/双参数回调）
                if self._callback:
                    try:
                        # 检测回调签名：尝试双参数，失败则用单参数
                        import inspect
                        sig = inspect.signature(self._callback)
                        if len(sig.parameters) >= 2:
                            status = self.detector.get_motion_status()
                            status["buffer_size"] = len(self.frame_buffer)
                            status["signing"] = self.signing_state
                            status["frame_rgb"] = rgb_frame
                            self._callback(None, status)
                        else:
                            # 单参数模式：只传rgb帧
                            self._callback(rgb_frame)
                    except Exception:
                        try:
                            self._callback(rgb_frame)
                        except Exception:
                            pass

                time.sleep(0.03)  # ~30fps

        except Exception as e:
            print(f"[SignRecognizer] Camera loop error: {e}")
        finally:
            cap.release()

    def _extract_and_infer(self, start_idx, end_idx):
        """
        从 buffer 中提取手语片段，送模型推理
        
        在子线程中执行，不阻塞摄像头采集
        """
        # 提取片段
        segment = self.frame_buffer[start_idx:end_idx + 1]
        if not segment:
            return

        raw_frames = [item[2] for item in segment]  # RGB frames

        # 防止频繁推理
        now = time.time()
        if now - self.last_infer_time < self.min_infer_interval:
            print(f"[SignRecognizer] Skipping inference (too soon, {(now - self.last_infer_time):.1f}s < {self.min_infer_interval}s)")
            return

        self.last_infer_time = now

        # 异步推理
        thread = threading.Thread(target=self._do_inference, args=(raw_frames,), daemon=True)
        thread.start()

    def _do_inference(self, raw_frames):
        """执行实际推理（在子线程中）"""
        try:
            # 模型未加载时跳过推理（预览模式）
            if not self.is_loaded or self.model is None or self.tokenizer is None:
                print("[SignRecognizer] 模型未加载，跳过推理（当前为预览模式）")
                return

            print(f"[SignRecognizer] 开始推理... ({len(raw_frames)}帧)")
            
            # 预处理
            frames, n_raw = preprocess_frames(raw_frames)
            if frames is None:
                return
            
            src_input = build_src_input(frames)

            with self._lock:
                with torch.no_grad():
                    frames_tensor = src_input['input_ids'].unsqueeze(0).to(self.device)
                    src_input_device = {
                        'input_ids': frames_tensor,
                        'src_length_batch': src_input['src_length_batch'],
                        'attention_mask': src_input['attention_mask'].to(self.device)
                    }
                    decoder_start_token_id = self.tokenizer.lang_code_to_id.get('zh_CN', 250020)
                    outputs = self.model.generate(
                        src_input_device,
                        max_new_tokens=150,
                        num_beams=4,
                        decoder_start_token_id=decoder_start_token_id
                    )

            text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            print(f'[SignRecognizer] ✅ 结果: "{text}"')

            # 回调返回文本结果
            if self._callback and text:
                try:
                    self._callback(text, {"type": "result", "text": text})
                except Exception as e:
                    print(f"[SignRecognizer] Callback error: {e}")

        except Exception as e:
            print(f"[SignRecognizer] Inference error: {e}")
            import traceback; traceback.print_exc()

    def import_video(self, video_path):
        """导入视频文件，提取RGB帧列表供GUI显示和后续推理

        Args:
            video_path: 视频文件路径

        Returns:
            list: RGB格式的numpy数组帧列表
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"[SignRecognizer] 无法打开视频: {video_path}")
                return []

            raw_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                raw_frames.append(rgb_frame)
            cap.release()

            print(f"[SignRecognizer] 视频导入成功: {video_path}, 共 {len(raw_frames)} 帧")
            return raw_frames
        except Exception as e:
            print(f"[SignRecognizer] 导入视频出错: {e}")
            return []

    def recognize_from_video(self, video_path):
        """从视频文件进行单次推理（兼容旧接口）"""
        if not self.is_loaded:
            if not self.init_model():
                return ""
        try:
            cap = cv2.VideoCapture(video_path)
            raw_frames = []
            while len(raw_frames) < 300:
                ret, frame = cap.read()
                if not ret:
                    break
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                raw_frames.append(rgb_frame)
            cap.release()
            if len(raw_frames) == 0:
                return ""

            frames, _ = preprocess_frames(raw_frames)
            if frames is None:
                return ""
            src_input = build_src_input(frames)

            with self._lock:
                with torch.no_grad():
                    frames_t = src_input['input_ids'].unsqueeze(0).to(self.device)
                    src_dev = {
                        'input_ids': frames_t,
                        'src_length_batch': src_input['src_length_batch'],
                        'attention_mask': src_input['attention_mask'].to(self.device)
                    }
                    dsid = self.tokenizer.lang_code_to_id.get('zh_CN', 250020)
                    outputs = self.model.generate(src_dev, max_new_tokens=150, num_beams=4, decoder_start_token_id=dsid)

            text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            return text
        except Exception as e:
            print(f"[SignRecognizer] Video inference error: {e}")
            return ""
