"""emotion 模型目录服务：扫描、选择持久化与路径安全。

只负责 ``backend/models/emotion/`` 这一个模块；dlib 与 openpose 的加载链路
由 ``model_assets.py`` 等既有模块管理，不在本模块范围内。

选择保存在 ``backend/outputs/model_selection.json``（不入库），读取时若记录
失效会回退到 ``DEFAULT_EMOTION_MODEL``。接口层只接受**纯文件名**，所有路径
都必须解析到模型目录内部，避免用户可控输入变成任意本地文件读取。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from backend.src.config.paths import (
    DEFAULT_EMOTION_MODEL,
    EMOTION_MODELS,
    OUTPUTS_ROOT,
)

MODULE_NAME = "emotion"
SELECTION_FILE = OUTPUTS_ROOT / "model_selection.json"
ALLOWED_SUFFIXES = frozenset({".pth", ".pt"})
# 小于 1 MiB 的文件不可能是可用权重（也挡住占位文件与截断下载）。
MIN_MODEL_BYTES = 1024 * 1024


def format_size(size: int) -> str:
    if size >= 1024 ** 3:
        return f"{size / 1024 ** 3:.2f} GB"
    if size >= 1024 ** 2:
        return f"{size / 1024 ** 2:.1f} MB"
    return f"{size / 1024:.1f} KB"


def safe_emotion_path(name: str) -> Path:
    """把用户提交的文件名解析为目录内的绝对路径，任何越界都抛 ``ValueError``。"""
    if not isinstance(name, str) or not name:
        raise ValueError("模型文件名不能为空")
    if "/" in name or "\\" in name or "\x00" in name:
        raise ValueError("模型名必须是纯文件名，不能包含路径分隔符")
    if name in (".", "..") or name != Path(name).name:
        raise ValueError("模型名必须是纯文件名")
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"只支持 {', '.join(sorted(ALLOWED_SUFFIXES))} 权重文件")
    root = EMOTION_MODELS.resolve()
    candidate = (root / name).resolve()
    # 符号链接指向目录外时 resolve() 会跳出 root，这里兜住。
    if not candidate.is_relative_to(root):
        raise ValueError("模型路径超出 backend/models/emotion/ 目录")
    if not candidate.is_file():
        raise ValueError(f"模型文件不存在：{name}")
    try:
        size = candidate.stat().st_size
    except OSError as exc:
        raise ValueError(f"无法读取模型文件：{name}") from exc
    if size < MIN_MODEL_BYTES:
        raise ValueError(f"模型文件过小（{size} 字节），可能未下载完整：{name}")
    return candidate


def list_options() -> list[dict[str, Any]]:
    """列出 emotion 目录下的可选权重，按文件名排序。"""
    if not EMOTION_MODELS.is_dir():
        return []
    options: list[dict[str, Any]] = []
    for path in sorted(EMOTION_MODELS.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        try:
            size = path.stat().st_size
            safe_emotion_path(path.name)
            available = True
        except (OSError, ValueError):
            available = False
        options.append({
            "file": path.name,
            "size": size,
            "size_label": format_size(size),
            "available": available,
        })
    return options


def _read_selection() -> str | None:
    try:
        data = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = data.get(MODULE_NAME) if isinstance(data, dict) else None
    return value if isinstance(value, str) else None


def get_selection() -> str:
    """返回当前选择的文件名；记录失效或无记录时回退到默认 / 首个可用权重。"""
    available = [option["file"] for option in list_options() if option["available"]]
    saved = _read_selection()
    if saved and saved in available:
        return saved
    if DEFAULT_EMOTION_MODEL.name in available:
        return DEFAULT_EMOTION_MODEL.name
    return available[0] if available else DEFAULT_EMOTION_MODEL.name


def selected_emotion_model() -> Path:
    """返回本次启动应加载的权重路径，供 ``AnalysisSession.start()`` 使用。"""
    name = get_selection()
    try:
        return safe_emotion_path(name)
    except ValueError:
        # 一个可用权重都没有：返回默认路径，让 start() 抛出可读的缺失错误。
        return EMOTION_MODELS / name


def resolve_emotion_model(explicit: str | Path | None = None) -> Path:
    """解析离线入口应使用的情绪权重路径。

    显式路径优先；未指定时跟随界面当前选择（``model_selection.json``）。
    线上会话与离线提特征必须共用同一权重，否则 ``prob_*`` 特征列分布漂移，
    走神分类器会静默降精度。所有离线脚本统一走这里，避免各自固定默认值。
    """
    if explicit:
        return Path(explicit)
    return selected_emotion_model()


def set_selection(name: str) -> str:
    """校验并原子写入选择，返回生效的文件名。"""
    path = safe_emotion_path(name)
    SELECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = SELECTION_FILE.with_suffix(SELECTION_FILE.suffix + ".tmp")
    temp.write_text(
        json.dumps({MODULE_NAME: path.name}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, SELECTION_FILE)
    return path.name


def emotion_catalog(session_active: bool = False) -> dict[str, Any]:
    """组装 ``GET /api/models`` 的响应。"""
    return {
        "module": MODULE_NAME,
        "current": get_selection(),
        "default": DEFAULT_EMOTION_MODEL.name,
        "options": list_options(),
        "session_active": bool(session_active),
        "applies": "next_start",
    }
