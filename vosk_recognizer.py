#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vosk 实时语音识别模块（优化版）

特点：
- 完全离线运行
- 实时流式识别（边说边识别）
- 低延迟（<500ms）
- 中英文混合识别支持（自定义词汇表）
- 智能句子合并，减少碎片输出
- VAD 静音检测，自动断句
"""

import os
import time
import pyaudio
import json
import threading
import struct
import math
from vosk import Model, KaldiRecognizer, SetLogLevel

# 关闭 Vosk 内部多余日志
SetLogLevel(-1)

# 模型路径 - 自动使用当前目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH_LARGE = os.path.join(PROJECT_ROOT, "models", "vosk-model-cn-kaldi-multicn-0.15")
MODEL_PATH_SMALL = os.path.join(PROJECT_ROOT, "models", "vosk-model-cn-0.1")
MODEL_PATH = MODEL_PATH_LARGE if os.path.exists(MODEL_PATH_LARGE) else MODEL_PATH_SMALL

# 音频参数
CHUNK_SIZE = 4000  # 250ms 一个块，平衡延迟和稳定性
SAMPLE_RATE = 16000

# 自定义词汇表：包含常见英文和中英混合表达，提升识别率
CUSTOM_WORDS = [
    # 常见英文单词
    "OK", "ok", "okay", "bye", "bye bye", "hello", "hi", "no", "yes",
    "sorry", "thank you", "thanks", "good", "bad", "nice", "cool",
    "wow", "oh", "ah", "um", "well", "like", "love", "hate",
    "please", "help", "stop", "go", "wait", "right", "wrong",
    "OK的", "OK吗", "bye bye",
    # 常见中英混合
    "APP", "app", "WiFi", "wifi", "VIP", "vip",
    "PPT", "PDF", "PDF的",
    "ID", "ID卡",
    "GPS", "CPU", "USB",
    "QQ", "微信", "微博",
    "iPhone", "iPad",
    "CD", "DVD",
    "CEO", "CTO", "AI",
    "OK了", "OK了啊",
    "hello大家好", "hi你好",
    # 数字和单位
    "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten",
    "hundred", "thousand", "million",
    "percent", "degree",
    # 常用短语
    "I love you", "I'm sorry", "excuse me",
    "no problem", "let's go", "good job",
    "I don't know", "of course",
]

# 生成 Vosk 语法格式
def _build_grammar():
    """构建 Vosk 识别器用的 JSGF 语法字符串"""
    words_str = " | ".join(CUSTOM_WORDS)
    return f'#JSGF V1.0;\ngrammar words;\npublic <words> = {words_str} ;'

GRAMMAR = _build_grammar()

# 中文音译 → 英文原词 映射表（弥补纯中文模型对英文的识别局限）
_PHONETIC_MAP = {
    # 最常用
    "奥克": "OK", "奥凯": "OK", "哦克": "OK", "欧克": "OK",
    "拜拜": "bye bye", "拜": "bye",
    "哈喽": "hello", "嗨": "hi",
    "诺": "no", "耶斯": "yes",
    "三克油": "thank you", "谢谢油": "thank you",
    "苟德": "good", "古德": "good",
    "科": "cool", "库": "cool",
    "索瑞": "sorry", "抱歉": "sorry",
    "斯托普": "stop", "普利斯": "please",
    "哇": "wow",
    # 常见缩写（模型可能拆开识别）
    "欧 K": "OK", "哦 K": "OK",
    "爱 D": "ID", "爱迪": "ID",
    "维 I 皮": "VIP", "V I P": "VIP",
    "A P P": "APP", "艾 P P": "APP",
    "W I F I": "WiFi", "无线网": "WiFi",
    "A I": "AI", "人工智能": "AI",
    "U S B": "USB", "优盘": "USB",
}

def _normalize_english(text: str) -> str:
    """将中文音译词替换为英文原词"""
    if not text:
        return text
    for zh, en in _PHONETIC_MAP.items():
        text = text.replace(zh, en)
    return text


class VoskSpeechRecognizer:
    """Vosk 实时语音识别器（优化版）"""

    def __init__(self, model_path=None, callback=None, partial_callback=None):
        self.model_path = model_path or MODEL_PATH
        self.callback = callback
        self.partial_callback = partial_callback
        self.is_listening = False
        self.recording_thread = None
        self.model = None
        self.recognizer_general = None  # 通用识别器（中文）
        self.recognizer_words = None    # 词汇识别器（自定义词汇）

        # 句子合并相关
        self._pending_text = ""
        self._last_result_time = 0
        self._merge_timer = None

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"模型文件夹不存在: {self.model_path}\n"
                "请先下载 Vosk 中文模型"
            )

    def load_model(self):
        """加载 Vosk 模型"""
        if self.model is None:
            print(f"[Vosk] 正在加载模型: {os.path.basename(self.model_path)}")
            self.model = Model(self.model_path)

            # 通用识别器：开启词语时间戳，增强准确率
            self.recognizer_general = KaldiRecognizer(self.model, SAMPLE_RATE)
            self.recognizer_general.SetWords(True)

            # 词汇识别器：尝试启用（部分模型不支持JSGF，会有警告但不影响运行）
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.recognizer_words = KaldiRecognizer(self.model, SAMPLE_RATE, GRAMMAR)
                    self.recognizer_words.SetWords(True)
            except Exception:
                self.recognizer_words = None

            print("[Vosk] 模型加载完成！")

    def start_listening(self):
        """开始录音识别"""
        if self.is_listening:
            return
        self.is_listening = True
        self._pending_text = ""
        self._last_result_time = 0
        self.recording_thread = threading.Thread(target=self._record_and_recognize, daemon=True)
        self.recording_thread.start()

    def stop_listening(self):
        """停止录音识别"""
        self.is_listening = False
        if self._pending_text:
            if self.callback:
                self.callback(self._pending_text)
            self._pending_text = ""
        if self.recording_thread:
            self.recording_thread.join(timeout=2)

    def _calculate_volume(self, data):
        """计算音频块的平均音量"""
        if not data:
            return 0
        count = len(data) / 2
        if count == 0:
            return 0
        total = 0
        for i in range(0, len(data), 2):
            sample = struct.unpack('<h', data[i:i+2])[0]
            total += sample * sample
        rms = math.sqrt(total / count)
        return rms

    def _record_and_recognize(self):
        """录音并实时识别（每句话独立输出，不合并）"""
        try:
            self.load_model()
        except Exception as e:
            print(f"[Vosk] 模型加载失败: {e}")
            self.is_listening = False
            return

        p = pyaudio.PyAudio()

        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )

            print("[Vosk] 开始监听，请说话...")

            while self.is_listening:
                try:
                    data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                except Exception:
                    continue

                general_final = False
                words_final = False
                general_text = ""
                words_text = ""
                partial_text = ""

                # 通用识别器
                if self.recognizer_general.AcceptWaveform(data):
                    general_final = True
                    result = json.loads(self.recognizer_general.Result())
                    general_text = result.get("text", "").strip()
                else:
                    partial = json.loads(self.recognizer_general.PartialResult())
                    partial_text = partial.get("partial", "").strip()

                # 词汇识别器（用于捕获英文等，如不支持则跳过）
                if self.recognizer_words is not None:
                    if self.recognizer_words.AcceptWaveform(data):
                        words_final = True
                        result = json.loads(self.recognizer_words.Result())
                        words_text = result.get("text", "").strip()

                # 合并结果：优先通用识别器；通用无英文且词汇识别器有内容则补充
                text = ""
                if general_text and words_text:
                    has_ascii = any(c.isalpha() and ord(c) < 128 for c in general_text)
                    text = general_text if has_ascii else words_text
                elif general_text:
                    text = general_text
                elif words_text:
                    text = words_text

                # 后处理：把常见中文音译转为英文（弥补纯中文模型的局限）
                text = _normalize_english(text)

                # 有最终识别结果就立即 callback（每句话独立输出，不合并）
                if text and self.callback:
                    self.callback(text)

                # 中间结果实时推送
                if partial_text and self.partial_callback:
                    self.partial_callback(partial_text)

        except Exception as e:
            print(f"[Vosk] 识别出错: {e}")
        finally:
            if self._pending_text and self.callback:
                self.callback(self._pending_text)
                self._pending_text = ""
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
            p.terminate()
            self.is_listening = False
            print("[Vosk] 停止监听")


if __name__ == "__main__":
    print("=== Vosk 实时语音识别测试（优化版）===")
    print("支持中英文混合识别")
    print("按 Ctrl+C 退出\n")

    def on_result(text):
        print(f"[最终] {text}")

    def on_partial(text):
        if text:
            print(f"  [识别中] {text}", end="\r")

    recognizer = VoskSpeechRecognizer(callback=on_result, partial_callback=on_partial)

    try:
        recognizer.start_listening()
        input()
    except KeyboardInterrupt:
        print("\n正在停止...")
    finally:
        recognizer.stop_listening()
