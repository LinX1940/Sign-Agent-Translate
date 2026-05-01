#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
无声手语翻译与交互系统

功能：
1. 手语识别：通过摄像头捕捉手语动作，实时识别为文字（待接入模型）
2. 语音转文字：麦克风接收语音，本地模型转文字实时显示
3. 离线保障：在无网环境也能保障沟通

作者：软件应用组 章颖
日期：2026-04-15

模块化设计说明：
- 核心功能与平台相关代码分离
- 支持PC端和边缘端平台
- 通过配置文件适配不同环境
"""

import tkinter as tk
from tkinter import ttk
import threading
import time
import os
import platform
import cv2
import numpy as np
from PIL import Image, ImageTk

# 尝试导入语音识别模块（优先使用 Vosk）
try:
    from vosk_recognizer import VoskSpeechRecognizer
    SPEECH_RECOGNIZER_AVAILABLE = True
    SPEECH_ENGINE = "vosk"
except ImportError:
    try:
        from speech_recognizer import SpeechRecognizer
        SPEECH_RECOGNIZER_AVAILABLE = True
        SPEECH_ENGINE = "whisper"
    except ImportError:
        SPEECH_RECOGNIZER_AVAILABLE = False
        SPEECH_ENGINE = None
    print("警告：语音识别模块未找到，语音识别功能不可用")

# 尝试导入手语识别模块
try:
    from sign_recognizer import SignRecognizer
    SIGN_RECOGNIZER_AVAILABLE = True
except ImportError as e:
    SIGN_RECOGNIZER_AVAILABLE = False
    print(f"警告：手语识别模块未找到 ({e})，手语识别功能不可用")

# 尝试导入模型推理模块（真实推理，替代模拟数据）
try:
    from sign_inference import SignInference
    INFERENCE_AVAILABLE = True
except ImportError as e:
    INFERENCE_AVAILABLE = False
    print(f"警告：推理模块未找到 ({e})，将使用演示模式")

# 平台检测
PLATFORM = platform.system().lower()
IS_EDGE_DEVICE = False  # 边缘设备标识

# 配置文件路径
CONFIG_DIR = os.path.join(os.path.dirname(__file__), 'config')
PC_CONFIG = os.path.join(CONFIG_DIR, 'pc_config.py')
EDGE_CONFIG = os.path.join(CONFIG_DIR, 'edge_config.py')

# 确保配置目录存在
os.makedirs(CONFIG_DIR, exist_ok=True)

# 核心功能模块
class CoreTranslator:
    """核心翻译功能模块"""
    def __init__(self, is_offline=False):
        """初始化核心翻译器"""
        self.is_offline = is_offline
        self.is_running = False
        
        # 加载配置
        self.load_config()
        
        # 手语识别器（视频导入和摄像头功能，含动作检测+SignCL推理）
        self.sign_recognizer = None
        self.is_sign_running = False
        if SIGN_RECOGNIZER_AVAILABLE:
            try:
                self.sign_recognizer = SignRecognizer(model_dir="D:/my_sign_model")
                print("[CoreTranslator] SignRecognizer created (SignCL model)")
            except Exception as e:
                print(f"[CoreTranslator] SignRecognizer create failed: {e}")
                self.sign_recognizer = SignRecognizer()  # 回退到基础版
        
        # 手语模型推理引擎（真实推理）
        self.sign_inference = None
        if INFERENCE_AVAILABLE:
            try:
                self.sign_inference = SignInference()
                print("[CoreTranslator] 推理引擎已初始化")
            except Exception as e:
                print(f"[CoreTranslator] 推理引擎初始化失败: {e}")
        
        # 语音识别器
        self.speech_recognizer = None
        self.is_speech_recording = False
    
    def init_speech_recognizer(self, model_size="base"):
        """初始化语音识别器"""
        if not SPEECH_RECOGNIZER_AVAILABLE:
            print("语音识别模块不可用")
            return False
        try:
            if SPEECH_ENGINE == "vosk":
                self.speech_recognizer = VoskSpeechRecognizer()
                return True
            else:
                self.speech_recognizer = SpeechRecognizer(
                    model_size=model_size,
                    language="zh",
                    use_gpu=self.config.get('use_gpu', False)
                )
                return True
        except Exception as e:
            print(f"语音识别器初始化失败: {e}")
            return False
    
    def load_config(self):
        """加载配置文件"""
        if IS_EDGE_DEVICE:
            self.config = self.load_edge_config()
        else:
            self.config = self.load_pc_config()
    
    def load_pc_config(self):
        """加载PC端配置"""
        return {
            'recognition_interval': 2,
            'model_path': 'models/pc_model',
            'use_gpu': True
        }
    
    def load_edge_config(self):
        """加载边缘端配置"""
        return {
            'recognition_interval': 3,
            'model_path': 'models/edge_model',
            'use_gpu': False
        }
    
    def start_recognition(self):
        """开始识别"""
        self.is_running = True
    
    def stop_recognition(self):
        """停止识别"""
        self.is_running = False
    
    def start_speech_recognition(self, callback=None, partial_callback=None):
        """开始语音识别
        
        Args:
            callback: 完整句子的回调（一句话说完后触发）
            partial_callback: 中间结果的回调（边说边触发，用于实时显示）
        """
        if self.speech_recognizer is None:
            if not self.init_speech_recognizer():
                return False
        
        if SPEECH_ENGINE == "vosk":
            self.speech_recognizer.callback = callback
            self.speech_recognizer.partial_callback = partial_callback
            self.speech_recognizer.start_listening()
        else:
            if callback:
                self.speech_recognizer.set_result_callback(callback)
            self.speech_recognizer.start_recording()
        
        self.is_speech_recording = True
        return True
    
    def stop_speech_recognition(self):
        """停止语音识别"""
        if self.speech_recognizer:
            if SPEECH_ENGINE == "vosk":
                self.speech_recognizer.stop_listening()
            else:
                self.speech_recognizer.stop_recording()
        self.is_speech_recording = False

    def init_sign_recognizer(self):
        """初始化手语识别器（加载SignCL模型）
        
        首次调用会加载模型到内存，需要10-20秒。
        后续调用直接返回True（已加载）。
        """
        if not SIGN_RECOGNIZER_AVAILABLE:
            return False
        if self.sign_recognizer is None:
            try:
                self.sign_recognizer = SignRecognizer(model_dir="D:/my_sign_model")
                print("[CoreTranslator] SignRecognizer created with model_dir")
            except Exception as e:
                print(f"[CoreTranslator] SignRecognizer create failed: {e}")
                return False
        # 确保模型已加载
        if self.sign_recognizer.is_loaded:
            return True
        try:
            print("[CoreTranslator] Loading SignCL model (this takes 10-20s)...")
            ok = self.sign_recognizer.init_model()
            if ok:
                print("[CoreTranslator] SignCL model loaded OK!")
            else:
                print("[CoreTranslator] SignCL model load FAILED!")
            return ok
        except Exception as e:
            print(f"[CoreTranslator] init_model exception: {e}")
            return False

    def import_video(self, video_path):
        """导入视频文件
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            list: 视频帧列表
        """
        if self.sign_recognizer is None:
            if not self.init_sign_recognizer():
                return []
        return self.sign_recognizer.import_video(video_path)

    def start_sign_recognition(self, callback=None, camera_index=0):
        """
        开始手语识别（摄像头实时模式）
        
        Args:
            callback: 回调函数 callback(frame: np.ndarray)，接收RGB格式帧
            camera_index: 摄像头索引，默认0
        """
        if self.sign_recognizer is None:
            # 只创建基础版（不加载SignCL模型），让摄像头先跑起来
            try:
                self.sign_recognizer = SignRecognizer()
            except Exception as e:
                print(f"SignRecognizer create failed: {e}")
                return False
        
        # 包装回调，确保线程安全
        def safe_callback(frame):
            if callback:
                callback(frame)
        
        if self.sign_recognizer.start_camera(callback=safe_callback, camera_index=camera_index):
            self.is_sign_running = True
            return True
        return False

    def stop_sign_recognition(self):
        """停止手语识别"""
        if self.sign_recognizer:
            self.sign_recognizer.stop_camera()
        self.is_sign_running = False

    def is_camera_running(self):
        """检查摄像头是否正在运行"""
        if self.sign_recognizer:
            return self.sign_recognizer.is_camera_running()
        return False

# GUI模块（仅PC端使用）
class SignLanguageTranslator:
    def __init__(self, root):
        """初始化应用"""
        self.root = root
        self.root.title("无声手语翻译与交互系统")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # 状态变量
        self.is_offline = False
        
        # 创建核心翻译器
        self.core_translator = CoreTranslator(is_offline=self.is_offline)
        
        # 当前中间文本（状态栏预览用）
        self.current_partial_text = ""
        
        # 创建主界面
        self.create_widgets()
    
    def create_widgets(self):
        """创建界面组件"""
        # 标题栏
        title_frame = ttk.Frame(self.root, padding="5")
        title_frame.pack(fill=tk.X, pady=(5, 0))
        
        title_label = ttk.Label(title_frame, text="无声手语翻译与交互系统", font=("SimHei", 16, "bold"))
        title_label.pack()
        
        # 主内容区
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 控制按钮区域
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=5)
        
        # 麦克风按钮
        self.mic_btn = ttk.Button(control_frame, text="🎤 开始录音", command=self.toggle_microphone)
        self.mic_btn.pack(side=tk.LEFT, padx=5)

        # 手语识别按钮
        if SIGN_RECOGNIZER_AVAILABLE:
            self.sign_btn = ttk.Button(control_frame, text="🖐️ 开始手语识别", command=self.toggle_sign_recognition)
            self.sign_btn.pack(side=tk.LEFT, padx=5)
            
            # 导入视频按钮
            self.import_btn = ttk.Button(control_frame, text="📹 导入视频", command=self.import_video)
            self.import_btn.pack(side=tk.LEFT, padx=5)
        else:
            self.sign_btn = None
            self.import_btn = None

        # 清空记录按钮
        self.clear_btn = ttk.Button(control_frame, text="🗑 清空记录", command=self.clear_records)
        self.clear_btn.pack(side=tk.LEFT, padx=5)
        
        # 离线模式切换按钮
        self.offline_btn = ttk.Button(control_frame, text="切换到离线模式", command=self.toggle_offline)
        self.offline_btn.pack(side=tk.LEFT, padx=5)
        
        # 显示区域 - 左右两部分
        display_frame = ttk.Frame(main_frame)
        display_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # 左侧：视频/摄像头显示（占1/3屏幕）
        video_frame = ttk.LabelFrame(display_frame, text="视频/摄像头", padding="10", width=400)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=5, ipadx=5, ipady=5)
        
        # 视频显示标签
        self.video_label = ttk.Label(video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # 视频控制按钮
        video_control_frame = ttk.Frame(video_frame)
        video_control_frame.pack(fill=tk.X, pady=5)
        
        self.play_btn = ttk.Button(video_control_frame, text="▶ 播放视频", command=self.play_video)
        self.play_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = ttk.Button(video_control_frame, text="⏹ 停止播放", command=self.stop_video)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # 视频手语识别按钮
        self.recognize_btn = ttk.Button(video_control_frame, text="🔍 识别手语", command=self.recognize_sign_language)
        self.recognize_btn.pack(side=tk.LEFT, padx=5)
        
        # 摄像头实时识别按钮（已移除抓取按钮，改为全自动）
        
        # 视频相关变量
        self.current_video_frames = []
        self.video_playing = False
        self.video_thread = None
        self.video_index = 0
        
        # 右侧：识别结果（占2/3屏幕）
        result_frame = ttk.LabelFrame(display_frame, text="识别结果", padding="10")
        result_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, ipadx=5, ipady=5)
        
        # 手语识别结果
        self.sign_result = tk.Text(result_frame, height=10, width=30, font=("SimHei", 12), wrap=tk.WORD)
        sign_scroll = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.sign_result.yview)
        self.sign_result.configure(yscrollcommand=sign_scroll.set)
        self.sign_result.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=5)
        sign_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.sign_result.insert(tk.END, "等待手语识别...")
        self.sign_result.config(state=tk.DISABLED)
        
        # 语音识别结果
        self.speech_result = tk.Text(result_frame, height=10, width=30, font=("SimHei", 12), wrap=tk.WORD, spacing3=4)
        speech_scroll = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.speech_result.yview)
        self.speech_result.configure(yscrollcommand=speech_scroll.set)
        self.speech_result.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, pady=5)
        speech_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.speech_result.insert(tk.END, "等待语音输入...")
        self.speech_result.config(state=tk.DISABLED)

        # 文本标签样式
        self.speech_result.tag_configure("confirmed", foreground="#000000")   # 已确认结果：黑色
        self.speech_result.tag_configure("preview", foreground="#999999")      # 实时预览：灰色
        self.speech_result.tag_configure("timestamp", foreground="#aaaaaa", font=("SimHei", 9))  # 时间戳
        
        # 状态提示
        status_frame = ttk.Frame(main_frame)
        status_frame.pack(fill=tk.X, pady=2)
        
        self.status_var = tk.StringVar(value="就绪")
        status_label = ttk.Label(status_frame, textvariable=self.status_var, font=("SimHei", 10))
        status_label.pack(side=tk.LEFT, padx=5)
        
        # 识别引擎提示
        engine_text = f"语音：{SPEECH_ENGINE.upper() if SPEECH_ENGINE else '不可用'}"
        if SPEECH_ENGINE == "vosk":
            engine_text += "（实时流式）"
        if SIGN_RECOGNIZER_AVAILABLE:
            sign_mode = "真实推理" if INFERENCE_AVAILABLE else "演示模式"
            engine_text += f" | 手语：{sign_mode}"
        engine_label = ttk.Label(status_frame, text=engine_text, font=("SimHei", 9), foreground="gray")
        engine_label.pack(side=tk.RIGHT, padx=5)

    def clear_records(self):
        """清空所有记录"""
        self.sign_result.config(state=tk.NORMAL)
        self.sign_result.delete(1.0, tk.END)
        self.sign_result.insert(tk.END, "等待手语识别...")
        self.sign_result.config(state=tk.DISABLED)
        
        self.speech_result.config(state=tk.NORMAL)
        self.speech_result.delete(1.0, tk.END)
        self.speech_result.insert(tk.END, "等待语音输入...")
        self.speech_result.config(state=tk.DISABLED)
    
    def toggle_offline(self):
        """切换离线模式"""
        self.is_offline = not self.is_offline
        self.core_translator.is_offline = self.is_offline
        if self.is_offline:
            self.offline_btn.config(text="切换到在线模式")
            self.status_var.set("当前模式：离线")
        else:
            self.offline_btn.config(text="切换到离线模式")
            self.status_var.set("当前模式：在线")
    
    def toggle_microphone(self):
        """切换麦克风状态"""
        if self.core_translator.is_speech_recording:
            # 停止录音
            self.core_translator.stop_speech_recognition()
            self.mic_btn.config(text="🎤 开始录音")
            self.status_var.set("麦克风已关闭")
            self.current_partial_text = ""
            # 停止时如果有预览行，确认它
            self._confirm_preview()
        else:
            # 最终结果回调：先清预览，再写确认结果
            def on_final_result(text):
                if not text:
                    return
                self.current_partial_text = ""
                # 在主线程里执行：清除预览行 + 追加确认行
                self.root.after(0, lambda: self._append_confirmed(self.speech_result, text))
            
            # 中间结果回调：实时预览（灰色显示在文本框底部）
            def on_partial_result(text):
                if text and text != self.current_partial_text:
                    self.current_partial_text = text
                    self.root.after(0, lambda: self._update_preview(text))
            
            partial_cb = on_partial_result if SPEECH_ENGINE == "vosk" else None
            
            if self.core_translator.start_speech_recognition(
                callback=on_final_result,
                partial_callback=partial_cb
            ):
                self.mic_btn.config(text="🔴 停止录音")
                self.current_partial_text = ""
                self.status_var.set("正在录音，请说话...")
            else:
                self.status_var.set("语音识别不可用")

    def import_video(self):
        """导入视频文件"""
        from tkinter import filedialog
        
        # 打开文件选择对话框
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频文件", "*.mp4;*.avi;*.mov"), ("所有文件", "*.*")]
        )
        
        if file_path:
            self.status_var.set("正在导入视频...")
            self.root.update()
            
            # 导入视频
            frames = self.core_translator.import_video(file_path)
            
            if frames:
                self.status_var.set(f"视频导入成功，共 {len(frames)} 帧")
                # 保存帧列表
                self.current_video_frames = frames
                # 显示第一帧
                if frames:
                    self._display_frame(frames[0])
            else:
                self.status_var.set("视频导入失败")

    def play_video(self):
        """播放视频"""
        if not self.current_video_frames:
            self.status_var.set("请先导入视频")
            return
        
        if self.video_playing:
            return
        
        self.video_playing = True
        self.video_index = 0
        
        def play_thread():
            while self.video_playing and self.video_index < len(self.current_video_frames):
                frame = self.current_video_frames[self.video_index]
                self._display_frame(frame)
                self.video_index += 1
                # 控制播放速度（约30fps）
                time.sleep(0.033)
            
            if self.video_playing:
                self.video_playing = False
                self.status_var.set("视频播放完成")
        
        self.video_thread = threading.Thread(target=play_thread, daemon=True)
        self.video_thread.start()
        self.status_var.set("视频播放中...")

    def stop_video(self):
        """停止视频播放"""
        self.video_playing = False
        if self.video_thread:
            self.video_thread.join(timeout=1)
        self.status_var.set("视频已停止")

    def _do_camera_inference(self, frames):
        """摄像头帧序列异步推理"""
        def do_infer():
            try:
                infer = self.core_translator.sign_inference
                if infer is not None:
                    text = infer.predict_video(frames, sample_rate=min(10, len(frames)//3))
                else:
                    text = "（演示模式）"
                self.root.after(0, lambda t=text: self._append_sign_result(t))
                self.root.after(0, lambda: self.status_var.set("手语识别完成"))
            except Exception as e:
                print(f"[camera-infer] 推理出错: {e}")
        import threading
        threading.Thread(target=do_infer, daemon=True).start()

    def snap_recognize(self):
        """手动抓取当前画面进行手语识别（点击触发）"""
        if self._camera_snap_frame is None:
            self.status_var.set("请先启动摄像头")
            return
        
        self.status_var.set("正在识别当前画面...")
        # 用最近一帧重复多次模拟视频输入（单帧→多帧）
        frames = [self._camera_snap_frame] * 15  # 复制15帧凑够序列
        self._do_camera_inference(frames)

    def recognize_sign_language(self):
        """识别视频中的手语（真实模型推理）"""
        if not self.current_video_frames:
            self.status_var.set("请先导入视频")
            return
        
        self.status_var.set("正在识别手语...")
        self.root.update()
        
        # 真实推理
        def recognize_thread():
            try:
                if self.core_translator.sign_inference is not None:
                    # 使用真实模型进行视频帧序列预测（多数投票）
                    recognized_text = self.core_translator.sign_inference.predict_video(
                        self.current_video_frames,
                        sample_rate=15  # 每15帧采一帧
                    )
                else:
                    # 回退：无推理引擎时使用模拟数据（演示模式）
                    time.sleep(2)
                    recognized_text = "你好，很高兴认识你（演示模式）"
                
                # 更新UI
                self.root.after(0, lambda: self._append_sign_result(recognized_text))
                self.root.after(0, lambda: self.status_var.set("手语识别完成"))
            except Exception as e:
                error_msg = f"识别出错：{e}"
                print(f"[recognize] {error_msg}")
                self.root.after(0, lambda: self._append_sign_result(error_msg))
                self.root.after(0, lambda: self.status_var.set("识别失败"))
        
        # 启动识别线程
        thread = threading.Thread(target=recognize_thread, daemon=True)
        thread.start()

    def _append_sign_result(self, text):
        """追加手语识别结果"""
        self.sign_result.config(state=tk.NORMAL)
        
        current = self.sign_result.get("1.0", tk.END).strip()
        if current in ("等待手语识别...", ""):
            self.sign_result.delete(1.0, tk.END)
            self.sign_result.insert(tk.END, text)
        else:
            self.sign_result.insert(tk.END, "\n" + text)
        
        # 限制显示的行数
        all_lines = [l for l in self.sign_result.get("1.0", tk.END).split("\n") if l.strip()]
        while len(all_lines) > 10:
            self.sign_result.delete("1.0", "2.0")
            all_lines = [l for l in self.sign_result.get("1.0", tk.END).split("\n") if l.strip()]
        
        self.sign_result.see(tk.END)
        self.sign_result.config(state=tk.DISABLED)

    def toggle_sign_recognition(self):
        """切换手语识别状态（6秒定时采样模式）"""
        if self.core_translator.is_sign_running:
            self.core_translator.stop_sign_recognition()
            self.sign_btn.config(text="👆️ 开始手语识别")
            self.status_var.set("手语识别已停止")
            self._show_blank_video()
            self._camera_frame_buffer = []
            self._camera_snap_frame = None
            self._last_infer_time = 0
        else:
            self.status_var.set("正在启动摄像头...")
            self.root.update()

            self._camera_frame_buffer = []
            self._camera_snap_frame = None
            self._last_infer_time = 0
            self._infer_interval = 10.0

            def on_sign_result(frame):
                self._display_frame(frame)
                self._camera_frame_buffer.append(frame.copy())
                if len(self._camera_frame_buffer) > 150:
                    self._camera_frame_buffer = self._camera_frame_buffer[-90:]
                now = time.time()
                if now - self._last_infer_time >= self._infer_interval and len(self._camera_frame_buffer) >= 10:
                    print(f"[camera] 定旱推理! 缓冲{len(self._camera_frame_buffer)}希")
                    self._do_camera_inference(list(self._camera_frame_buffer))
                    self._camera_frame_buffer = []
                    self._last_infer_time = now

            if self.core_translator.start_sign_recognition(callback=on_sign_result, camera_index=0):
                self.sign_btn.config(text="🔴 停止手语识别")
                self.status_var.set("摄像头已启动，每10秒采样一次")
            else:
                self.status_var.set("摄像头启动失败，请查看设备")

    def _show_blank_video(self):
        """显示空白占位图（关闭摄像头/无视频时使用）"""
        try:
            # 创建纯色占位图
            blank = Image.new('RGB', (640, 480), color=(240, 240, 240))
            photo = ImageTk.PhotoImage(image=blank)
            # 先清空 image，避免残留帧
            self.video_label.config(image="", text="")
            self.video_label.image = None
            # 再设置空白图 + 提示文字
            self.video_label.config(image=photo)
            self.video_label.image = photo
            self.video_label.config(text="等待导入视频或启动摄像头...")
        except Exception as e:
            print(f"显示空白画面错误: {e}")

    def _display_frame(self, frame):
        """显示帧到GUI"""
        try:
            # 转换帧为Tkinter可用的格式
            img = Image.fromarray(frame)
            
            # 限制最大尺寸
            max_width = 640
            max_height = 480
            
            # 保持 aspect ratio 缩放
            img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            
            photo = ImageTk.PhotoImage(image=img)
            
            # 更新标签（清掉空白提示文字）
            self.video_label.config(image=photo, text="")
            self.video_label.image = photo  # 保持引用，避免被垃圾回收
        except Exception as e:
            print(f"显示帧错误: {e}")
    
    def _update_preview(self, text):
        """在文本框底部实时更新预览行（灰色）"""
        widget = self.speech_result
        widget.config(state=tk.NORMAL)
        
        # 检查是否已有预览行（最后一行是灰色的）
        end_line = widget.index("end-1c").split(".")[0]
        if end_line and int(end_line) > 0:
            # 检查最后一行是否是预览标签
            try:
                tags = widget.tag_names(f"{end_line}.0")
                if "preview" in tags:
                    # 替换预览行内容
                    widget.delete(f"{end_line}.0", f"{end_line}.end")
                    widget.insert(f"{end_line}.0", text, "preview")
                    widget.see(tk.END)
                    widget.config(state=tk.DISABLED)
                    return
            except Exception:
                pass
        
        # 没有预览行，新增一行
        current = widget.get("1.0", tk.END).strip()
        if current in ("等待语音输入...", ""):
            widget.delete(1.0, tk.END)
            widget.insert(tk.END, text, "preview")
        else:
            widget.insert(tk.END, "\n" + text, "preview")
        widget.see(tk.END)
        widget.config(state=tk.DISABLED)
    
    def _confirm_preview(self):
        """将底部预览行转为确认行（灰色→黑色）"""
        widget = self.speech_result
        widget.config(state=tk.NORMAL)
        end_line = widget.index("end-1c").split(".")[0]
        if end_line and int(end_line) > 0:
            try:
                tags = widget.tag_names(f"{end_line}.0")
                if "preview" in tags:
                    # 把预览标签替换为确认标签
                    line_text = widget.get(f"{end_line}.0", f"{end_line}.end").strip()
                    if line_text:
                        widget.delete(f"{end_line}.0", f"{end_line}.end")
                        widget.insert(f"{end_line}.0", line_text, "confirmed")
            except Exception:
                pass
        widget.config(state=tk.DISABLED)
    
    # 最多保留的历史条数
    MAX_HISTORY = 8

    def _append_confirmed(self, text_widget, content):
        """追加已确认的结果（黑色文字），写入前先清除底部预览行，并最多保留 MAX_HISTORY 条"""
        text_widget.config(state=tk.NORMAL)

        # 先把底部的预览行删掉，避免被新内容覆盖或重复
        end_line = text_widget.index("end-1c").split(".")[0]
        try:
            if end_line and int(end_line) > 0:
                tags = text_widget.tag_names(f"{end_line}.0")
                if "preview" in tags:
                    line_start = f"{end_line}.0"
                    prev_char = text_widget.index(f"{line_start} - 1c")
                    if text_widget.get(prev_char) == "\n":
                        text_widget.delete(prev_char, f"{end_line}.end")
                    else:
                        text_widget.delete(line_start, f"{end_line}.end")
        except Exception:
            pass

        current = text_widget.get("1.0", tk.END).strip()
        if current in ("等待语音输入...", "等待手语识别...", ""):
            text_widget.delete(1.0, tk.END)
            text_widget.insert(tk.END, content, "confirmed")
        else:
            text_widget.insert(tk.END, "\n" + content, "confirmed")

        # 超过 MAX_HISTORY 条时，删掉最旧的一条（第一行）
        all_lines = [l for l in text_widget.get("1.0", tk.END).split("\n") if l.strip()]
        while len(all_lines) > self.MAX_HISTORY:
            # 删除第一行及其后面的换行符
            first_end = text_widget.index("1.end")
            next_char = text_widget.index("1.end + 1c")
            if text_widget.get(next_char) == "\n" or text_widget.compare(next_char, "<", "end"):
                text_widget.delete("1.0", "2.0")
            else:
                text_widget.delete("1.0", first_end)
            all_lines = [l for l in text_widget.get("1.0", tk.END).split("\n") if l.strip()]

        text_widget.see(tk.END)
        text_widget.config(state=tk.DISABLED)
    
    def append_result(self, text_widget, content):
        """追加显示结果（兼容旧接口）"""
        self._append_confirmed(text_widget, content)
    
    def append_sign_result(self, content):
        """追加手语识别结果（供手语模型接入后调用）"""
        self.root.after(0, lambda: self.append_result(self.sign_result, content))
    
    def run(self):
        """运行应用"""
        self.root.mainloop()

def run_edge_device():
    """在边缘设备上运行"""
    global IS_EDGE_DEVICE
    IS_EDGE_DEVICE = True
    
    print("=== 边缘端手语翻译系统 ===")
    print("正在加载边缘端配置...")
    
    translator = CoreTranslator(is_offline=True)
    print(f"配置加载完成：{translator.config}")
    
    print("按Ctrl+C停止...")
    translator.start_recognition()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n停止识别...")
        translator.stop_recognition()
        print("系统已停止")

if __name__ == "__main__":
    if IS_EDGE_DEVICE:
        run_edge_device()
    else:
        root = tk.Tk()
        app = SignLanguageTranslator(root)
        app.run()
