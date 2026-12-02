"""情绪模型适配器层：网络结构、前处理、标签重映射与权重判别。

本模块是「模型层」。业务层（``use_model.EmotionRecognizer``）只依赖
:class:`EmotionModel` 协议，不关心具体架构、输入尺寸或训练时的标签顺序。

接入新权重的规则：

* 与已注册架构同构：把文件放进 ``backend/models/emotion/``，在界面选择即可，
  业务代码零改动；
* 全新架构：在 :data:`ADAPTER_SPECS` 注册一个签名判别器与适配器工厂，
  改动仍然只落在本文件（模型层），业务层保持零改动。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, NamedTuple, Protocol, Type

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# 项目统一类别顺序（与 mind_wandering/config.py 的 EMOTIONS 一致）。
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
# ResEmoteNet 的训练标签顺序为 happy, surprise, sad, anger, disgust, fear, neutral。
# 下列元组给出「生成 FER 顺序第 i 个类别」时应读取的模型输出索引。
RESEMOTE_TO_FER = (3, 4, 5, 0, 2, 1, 6)


class EmotionModel(Protocol):
    """业务层唯一依赖的模型协议。"""

    name: str
    emotions: tuple[str, ...]

    def preprocess(self, face_img: np.ndarray) -> torch.Tensor:
        """BGR / 灰度人脸 ROI -> 带 batch 维的输入张量。"""
        ...

    def infer(self, face_img: np.ndarray) -> torch.Tensor:
        """人脸 ROI -> 已按 :data:`EMOTIONS` 顺序排列的七类 logits（未过 softmax）。"""
        ...


# --------------------------------------------------------------------------- #
# 网络结构（必须与各自训练脚本完全一致）
# --------------------------------------------------------------------------- #
class ImprovedEmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(ImprovedEmotionCNN, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ---- ResEmoteNet：结构内联自外部仓库 fuxian2/approach/ResEmoteNet.py ----
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResEmoteNet(nn.Module):
    def __init__(self):
        super(ResEmoteNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(256)
        self.res_block1 = ResidualBlock(256, 512, stride=2)
        self.res_block2 = ResidualBlock(512, 1024, stride=2)
        self.res_block3 = ResidualBlock(1024, 2048, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(2048, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.5)
        self.fc4 = nn.Linear(256, 7)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        x = self.se(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = F.relu(self.fc3(x))
        x = self.dropout2(x)
        return self.fc4(x)


# --------------------------------------------------------------------------- #
# 适配器
# --------------------------------------------------------------------------- #
class _BaseAdapter:
    """公共推理骨架：前处理 -> forward -> 标签重排。"""

    name = "base"
    emotions = tuple(EMOTIONS)

    def __init__(self, model: nn.Module, device: torch.device):
        self.device = device
        self.model = model.to(device)
        self.model.eval()

    def preprocess(self, face_img: np.ndarray) -> torch.Tensor:
        raise NotImplementedError

    def remap(self, logits: torch.Tensor) -> torch.Tensor:
        """默认：训练标签顺序已是 FER-2013 顺序。"""
        return logits

    def infer(self, face_img: np.ndarray) -> torch.Tensor:
        input_tensor = self.preprocess(face_img)
        with torch.no_grad():
            logits = self.model(input_tensor)[0]
        return self.remap(logits)


class CnnAdapter(_BaseAdapter):
    """旧自训 ImprovedEmotionCNN：48×48 单通道，仅除以 255。"""

    name = "cnn"

    def preprocess(self, face_img: np.ndarray) -> torch.Tensor:
        gray = (cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                if len(face_img.shape) == 3 else face_img)
        resized = cv2.resize(gray, (48, 48))
        normalized = resized.astype(np.float32) / 255.0
        return torch.FloatTensor(normalized).unsqueeze(0).unsqueeze(0).to(self.device)


class ResEmoteNetAdapter(_BaseAdapter):
    """ResEmoteNet：64×64 三通道灰度 + ImageNet 归一化，输出需重排。"""

    name = "resemotenet"

    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__(model, device)
        # 与 fuxian2 训练/评估脚本保持完全一致的前处理。
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def preprocess(self, face_img: np.ndarray) -> torch.Tensor:
        if len(face_img.shape) == 3:
            pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        else:
            pil = Image.fromarray(face_img)
        return self.transform(pil).unsqueeze(0).to(self.device)

    def remap(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.stack([logits[i] for i in RESEMOTE_TO_FER])


# --------------------------------------------------------------------------- #
# 注册表：新增架构时只需在此追加一项（模型层扩展，业务层零改动）
# --------------------------------------------------------------------------- #
def _is_resemotenet(state_dict: dict) -> bool:
    conv1 = state_dict.get('conv1.weight')
    return ('fc4.weight' in state_dict
            and conv1 is not None
            and getattr(conv1, 'shape', None) is not None
            and len(conv1.shape) == 4
            and conv1.shape[1] == 3)


class AdapterSpec(NamedTuple):
    name: str
    matches: Callable[[dict], bool]
    build: Callable[[], tuple[nn.Module, Type[_BaseAdapter]]]


ADAPTER_SPECS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        name="resemotenet",
        matches=_is_resemotenet,
        build=lambda: (ResEmoteNet(), ResEmoteNetAdapter),
    ),
    # 兜底：其余一律按旧自训 CNN 权重尝试加载；结构不符会在 load_state_dict 报错。
    AdapterSpec(
        name="cnn",
        matches=lambda state_dict: True,
        build=lambda: (ImprovedEmotionCNN(num_classes=len(EMOTIONS)), CnnAdapter),
    ),
)


def detect_adapter(state_dict: dict) -> str:
    """按 checkpoint 签名判别适配器名。抽成纯函数便于无权重单元测试。"""
    for spec in ADAPTER_SPECS:
        if spec.matches(state_dict):
            return spec.name
    raise RuntimeError("没有匹配的情绪模型适配器")


def build_adapter(model_path, device: torch.device | None = None) -> EmotionModel:
    """读取权重、自动判别架构并返回已就绪的适配器。

    抛出的异常统一带文件名与适配器名，便于 ``/api/session/start`` 直接展示。
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"情绪模型不存在：{path}")
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"无法读取情绪权重 {path.name}：{exc}") from exc

    state_dict = (checkpoint['model_state_dict']
                  if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint
                  else checkpoint)
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"权重 {path.name} 不是可识别的 state_dict")

    adapter_name = detect_adapter(state_dict)
    spec = next(spec for spec in ADAPTER_SPECS if spec.name == adapter_name)
    model, adapter_cls = spec.build()
    adapter = adapter_cls(model, device)
    try:
        adapter.model.load_state_dict(state_dict)
    except Exception as exc:
        raise RuntimeError(
            f"权重 {path.name} 与适配器 {adapter_name} 的结构不匹配：{exc}"
        ) from exc
    adapter.model.eval()
    return adapter
