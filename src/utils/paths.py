"""项目路径解析工具。

将所有相对项目根目录的路径（如 "data/raw"、"results/checkpoints"、"configs/config.yaml"）
统一解析为绝对路径，使各模块在任意 cwd 下（命令行 `python src/...`、PyCharm、
conda 环境等）都能正确定位文件，避免相对路径依赖运行时工作目录的问题。

使用示例：
    from src.utils.paths import PROJECT_ROOT, resolve
    cfg_path = resolve("configs", "config.yaml")
    processed = resolve("data", "processed")
"""
from pathlib import Path

# 本文件位于 src/utils/paths.py，因此 parents[2] 即为项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve(*parts: str) -> Path:
    """将相对项目根的路径片段解析为绝对路径。

    Args:
        *parts: 路径片段，如 ("data", "processed", "asyn_agg.csv") 或 ("configs/config.yaml",)。

    Returns:
        拼接到项目根目录后的绝对 Path 对象。
    """
    return PROJECT_ROOT.joinpath(*parts)
