import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


def plot_normal_distribution():

    # 创建画布
    fig, ax = plt.subplots(figsize=(8, 3), dpi=300)

    # Figure背景透明
    fig.patch.set_alpha(0)

    # Axes背景透明
    ax.set_facecolor('none')

    # 数据
    mu = 0
    sigma = 1

    x = np.linspace(-4, 4, 1000)
    y = norm.pdf(x, mu, sigma)

    color = "#6A4C93"

    # 半透明填充
    ax.fill_between(
        x,
        y,
        color=color,
        alpha=0.18,
        linewidth=0
    )

    # 曲线
    ax.plot(
        x,
        y,
        color=color,
        linewidth=3
    )

    # 去掉所有坐标轴
    ax.axis("off")

    # 留一点边距
    plt.margins(x=0.02, y=0.05)

    # 保存透明PNG
    plt.savefig(
        "normal_distribution.png",
        dpi=300,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()

    print("保存完成！")


if __name__ == "__main__":
    plot_normal_distribution()