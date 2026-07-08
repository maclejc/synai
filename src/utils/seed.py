"""随机种子设置工具。

统一为 PyTorch、NumPy、Python 内置 random 等多个随机源设置种子，
以保证实验结果的可复现性。需要注意的是，完全可复现还依赖硬件与
CUDA 版本，但本模块已覆盖可控的主要随机源。
"""
import torch
import numpy as np
import random
import os


def set_seed(seed: int = 42):
    """为所有相关随机源设置相同的种子，以保障实验可复现。

    Args:
        seed: 随机种子数值，默认为 42。

    Returns:
        None
    """
    # CPU 侧张量生成的随机源
    torch.manual_seed(seed)
    # 单卡 GPU 随机源
    torch.cuda.manual_seed(seed)
    # 多卡场景下所有 GPU 的随机源（单卡时也无副作用）
    torch.cuda.manual_seed_all(seed)
    # NumPy 随机源，影响数据采样、初始化等
    np.random.seed(seed)
    # Python 内置 random，常用于数据打乱、划分等
    random.seed(seed)
    # 使 cuDNN 选择确定性算法，避免非确定性卷积导致结果波动
    torch.backends.cudnn.deterministic = True
    # 关闭自动 benchmark，否则 cuDNN 会根据输入大小挑选最快算法，
    # 该选择过程本身具有随机性，会破坏可复现性
    torch.backends.cudnn.benchmark = False
    # 固定内置 hash 算法的种子，影响 dict 顺序等隐式行为
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to {seed} for all libraries")
