# 无声手语翻译与交互系统 — 运行说明

> **⚠️ 提交前必读：目录结构不可更改！**
> 本项目的代码之间存在**相对路径依赖**，解压后请**勿移动或重命名任何文件夹**，否则会导致模型加载失败。

***

## 📁 目录结构与路径依赖

```
last_wenjian/                          ← 解压后的根目录（名称可改）
│
├── Source code of the work/           ← ⭐ 应用源码（运行入口在此目录）
│   ├── hand_language.py               # 主程序（GUI界面）
│   ├── sign_inference.py              # 手语识别推理引擎
│   ├── sign_recognizer.py             # 视频/摄像头采集模块
│   ├── vosk_recognizer.py             # 语音识别模块（Vosk离线）
│   ├── config/
│   │   ├── pc_config.py               # PC端配置
│   │   └── edge_config.py             # 边缘端配置
│   ├── models/
│   │   └── vosk-model-cn-*.*/        # Vosk中文语音模型
│   ├── requirements.txt               # PC端Python依赖
│   ├── requirements_edge.txt          # 边缘端依赖
│   ├── install_dependencies.bat       # 一键安装脚本
│   └── README.md                      # 本文件
│
├── Model Construction Source Code/    ← ⭐ 模型构建源码 + 训练产物
│   └── model/
│       ├── extract_train.py           # 视频抽帧脚本
│       ├── train_model.py             # 模型训练脚本
│       ├── predict_videos.py          # 预测评估脚本
│       ├── gesture_model.h5           # 🔑 手语识别模型权重（44.8MB，**不可删除/移动**）
│       ├── gesture_train.csv          # 🔑 标签映射数据（**不可删除/移动**）
│       ├── gesture_test.csv
│       ├── 实验环境配置.docx            # 实验环境文档
│       └── 模型构建过程.docx            # 模型训练过程文档
│
├── Dataset/                           # 原始数据集
│   ├── video/                         # CE-CSL 手语视频（6010个mp4）
│   │   ├── train/
│   │   ├── dev/
│   │   └── test/
│   └── label/                         # CSV标签文件
│       ├── train.csv
│       ├── dev.csv
│       └── test.csv
```

### ⚠️ 路径依赖说明

`sign_inference.py` 通过**相对于** **`Source code of the work/`** **的固定路径**读取模型和标签：

| 文件                  | 期望路径（相对于项目根目录）                                           | 用途         |
| ------------------- | -------------------------------------------------------- | ---------- |
| `gesture_model.h5`  | `Model Construction Source Code/model/gesture_model.h5`  | CNN模型权重    |
| `gesture_train.csv` | `Model Construction Source Code/model/gesture_train.csv` | 417类中文句子标签 |

**如果移动了这两个文件或重命名了文件夹，手语识别功能将无法正常工作。**

***

## 系统要求

### PC端（评委评审用）

- **操作系统**：Windows 10 / Windows 11（64位）
- **Python 版本**：3.9 \~ 3.11（推荐 3.11.9）
- **硬件**：
  - **最低配置**：4GB+ 内存、任意摄像头 + 麦克风
  - **推荐配置**：8GB+ 内存、NVIDIA GPU（6GB+ 显存，支持 CUDA 11.x）、摄像头、麦克风
  - **开发/测试环境**：NVIDIA RTX 4050 Laptop GPU（6GB显存）、16GB 内存

***

## 实验环境配置（详细）

以下为项目**开发与测试时的实际运行环境**：

### 一、操作系统与硬件

| 项目     | 配置详情                                          |
| ------ | --------------------------------------------- |
| 操作系统   | Windows 10 (64位)                              |
| CPU 架构 | x86\_64 (AMD Ryzen)                           |
| 处理器    | AMD64 Family 25 Model 68 Stepping 1           |
| GPU    | NVIDIA GeForce RTX 4050 Laptop GPU（6GB GDDR6） |
| GPU 驱动 | CUDA 11.8 / cuDNN 9.01                        |

### 二、编程工具与解释器

| 工具        | 版本                | 说明                      |
| --------- | ----------------- | ----------------------- |
| Python    | **3.11.9**        | 主力开发版本（从 python.org 安装） |
| pip       | **24.0**          | Python 包管理器             |
| IDE / 编辑器 | VS Code 或 PyCharm | 开发调试工具（无特殊插件依赖）         |

> ⚠️ **Python 版本兼容性说明**：
>
> - Python 3.12+ 可能存在部分依赖不兼容（TensorFlow 2.x 对 3.12 支持有限制）
> - 推荐使用 **Python 3.11.9**，与本项目全部依赖完全兼容
> - 安装 Python 时请勾选 **"Add to PATH"**

### 三、依赖环境（完整列表与实测版本）

#### 核心框架（手语识别推理引擎）

| 依赖包              | 实测版本             | 最小版本要求    | 用途                                |
| ---------------- | ---------------- | --------- | --------------------------------- |
| **tensorflow**   | **2.21.0**       | >= 2.10.0 | CNN 手语模型（gesture\_model.h5）的加载与推理 |
| **torch**        | **2.7.1+cu118**  | >= 2.0.0  | SignCL 视频理解模型的骨干网络（ResNet18特征提取）  |
| **torchvision**  | **0.22.1+cu118** | >= 0.15.0 | 视觉变换（Resize/Crop/Normalize）       |
| **transformers** | **4.32.0**       | >= 4.30.0 | MBart 多语言翻译模型（中文输出生成）             |
| **einops**       | **0.8.2**        | >= 0.6.0  | 张量维度重排操作（SignCL 模型内部使用）           |

#### 图像与视频处理

| 依赖包               | 实测版本       | 用途                           |
| ----------------- | ---------- | ---------------------------- |
| **opencv-python** | **4.13.0** | 摄像头采集、视频帧读取、BGR↔RGB转换、图像缩放   |
| **Pillow**        | **12.2.0** | PIL 图像对象创建、图像显示到 Tkinter GUI |
| **numpy**         | **2.4.4**  | 数值数组运算、矩阵操作、图像归一化            |

#### 语音识别

| 依赖包         | 实测版本 | 用途                            |
| ----------- | ---- | ----------------------------- |
| **vosk**    | 已安装  | Vosk 中文离线语音识别引擎（实时流式转文字，无需联网） |
| **pyaudio** | 已安装  | 麦克风音频采集（PCM 格式输入 Vosk）        |

#### 其他依赖

| 依赖包                | 说明                                  |
| ------------------ | ----------------------------------- |
| **tkinter**        | Python 内置 GUI 框架，无需单独安装（Windows 自带） |
| **openai-whisper** | 备选语音识别方案（可选，需联网下载模型）                |

### 四、GPU 加速配置（可选但推荐）

如需 GPU 加速以提升推理速度，需满足以下条件：

| 组件           | 要求版本                                                                               |
| ------------ | ---------------------------------------------------------------------------------- |
| NVIDIA 显卡驱动  | >= 525.x                                                                           |
| CUDA Toolkit | 11.8（匹配 torch 的 cu118 后缀）                                                          |
| cuDNN        | 8.x \~ 9.x                                                                         |
| PyTorch 安装命令 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118` |

> 💡 **注意**：TensorFlow 在 Windows 原生环境下不支持 GPU（TF >= 2.11），CNN 模型推理默认走 CPU。如需 TF GPU 加速，请使用 WSL2。

***

## 环境安装

### 方法一：一键安装（推荐）

双击运行 `Source code of the work/install_dependencies.bat`

该脚本会自动完成：

1. ✅ 检测 Python 是否已安装（3.8\~3.11）
2. ✅ 升级 pip 到最新版
3. ✅ 安装 `requirements.txt` 中所有依赖
4. ✅ 安装 PyTorch CPU/GPU 版本

### 方法二：手动安装

打开命令行（CMD 或 PowerShell），执行：

```bash
# 0. 确认 Python 版本（建议 3.11.x）
python --version

# 1. 升级 pip
python -m pip install --upgrade pip

# 2. 安装基础依赖（含 TensorFlow、OpenCV、Pillow 等）
pip install -r "Source code of the work/requirements.txt"

# 3. 安装 PyTorch（根据是否有 GPU 选择其一）
#   有 NVIDIA GPU:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
#   仅 CPU:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 4. 安装 transformers 和 einops（SignCL 模型必需）
pip install transformers>=4.30.0 einops>=0.6.0

# 5. 验证安装是否成功
python -c "import tensorflow; import torch; import cv2; import vosk; print('✅ 所有核心依赖已就绪')"
```

***

## 启动运行

### PC端启动（GUI界面）

```bash
cd "last_wenjian\Source code of the work"
python hand_language.py
```

### 使用步骤

1. **导入视频** → 点击「📹 导入视频」，选择 `.mp4` 视频文件
2. **播放预览** → 点击「▶ 播放视频」查看画面
3. **手语识别** → 点击「🔍 识别手语」，系统将：
   - 从视频中采样关键帧
   - 送入 CNN 模型进行逐帧预测
   - 通过多数投票输出最终识别结果（中文句子）
4. **语音识别** → 点击「🎤 开始录音」，说话内容实时转文字显示

***

## 功能模块说明

### 1. 手语识别（真实模型推理）

- **技术方案**：CNN 图像分类模型（417类中文句子输出）
- **输入**：手语视频帧序列（RGB，128×128）
- **输出**：中文句子文本
- **推理策略**：均匀采样 + 多数投票（提高稳定性）
- **状态栏提示**：「手语：真实推理」表示已接入训练好的模型

### 2. 语音转文字

- **引擎**：Vosk 离线语音识别（完全本地运行，无需网络）
- **特性**：实时流式识别、中英文混合支持
- **备选**：OpenAI Whisper（需联网下载模型）

### 3. 双平台适配

- **PC端**：tkinter GUI 图形界面，完整功能
- **边缘端**：命令行界面，轻量级配置

***

## 边缘端部署

```bash
# 1. 安装边缘端轻量依赖
pip install -r "Source code of the work/requirements_edge.txt"

# 2. 运行（CLI模式）
cd "Source code of the work"
python hand_language.py --edge
```

***

## 注意事项

1. ✅ **首次运行会自动加载模型**（约 44.8MB），首次点「识别手语」时会有几秒加载时间
2. ⚠️ **摄像头权限**：使用摄像头实时识别时需授权
3. ⚠️ **麦克风权限**：使用语音识别时需授权
4. 💡 **无 TensorFlow 时回退**：如果未安装 TensorFlow，手语识别将进入演示模式（返回预设文字），不会报错崩溃
5. 📌 **视频格式**：目前支持 .mp4 / .avi / .mov 格式

***

## 故障排查

| 问题                                            | 解决方案                                                      |
| --------------------------------------------- | --------------------------------------------------------- |
| `找不到 gesture_model.h5`                        | 确认 `Model Construction Source Code/model/` 目录下存在该文件，且未被移动 |
| `未安装 TensorFlow`                              | 执行 `pip install tensorflow`                               |
| `ModuleNotFoundError: No module named 'vosk'` | 执行 `pip install vosk`                                     |
| 导入视频后画面不显示                                    | 确认视频文件未被其他程序占用                                            |
| 识别结果全是同一句话                                    | 检查是否处于"演示模式"（状态栏应显示「真实推理」）                                |

***

## 项目信息

- **作品名称**：无声手语翻译与交互系统
- **日期**：2026-04
- **比赛**：人工智能边缘智能应用挑战赛
- **技术栈**：TensorFlow 2.21 · PyTorch 2.7 · OpenCV 4.13 · tkinter · Vosk · Transformers · MBart
- **运行环境**：Windows 10 (64位) + Python 3.11.9 + CUDA 11.8 (GPU 可选)
- **开发工具**：VS Code / PyCharm

