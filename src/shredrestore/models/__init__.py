"""可选学习模块。仅在加载模型时引入 PyTorch。"""

import os
import sys
from pathlib import Path

scripts = Path(sys.prefix) / "Scripts"
if os.name == "nt" and (scripts / "msvcp140.dll").is_file():
    # Windows 虚拟环境中的 msvc-runtime 将依赖放在 Scripts 下。
    _runtime = os.add_dll_directory(str(scripts))

from .cnn_encoder import EdgeEncoder
from .transformer import CrossAttentionScorer

__all__ = ["EdgeEncoder", "CrossAttentionScorer"]
