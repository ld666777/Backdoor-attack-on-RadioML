import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 解决中文标题、中文坐标轴、负号乱码
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def add_bar_labels(ax, bars, fmt="{:.3f}", offset=0.02):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def main():
    base_dir = Path(r"D:\code\rml_badnets_cpu\runs\compare_all")
    csv_path = base_dir / "summary.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到文件: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = ["model", "clean_accuracy", "attack_success_rate"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"summary.csv 缺少必要列: {col}")

    # 按干净准确率降序排列
    df = df.sort_values("clean_accuracy", ascending=False).reset_index(drop=True)

    models = df["model"].tolist()
    clean_acc = df["clean_accuracy"].tolist()
    asr = df["attack_success_rate"].tolist()

    x = np.arange(len(models))
    width = 0.35

    # 1. 干净准确率柱状图
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(x, clean_acc, width=0.6, label="干净准确率")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30)
    ax.set_ylabel("干净准确率")
    ax.set_ylim(0, 1.05)
    ax.set_title("不同模型的干净准确率对比")
    ax.grid(axis="y", alpha=0.3)
    add_bar_labels(ax, bars)
    fig.tight_layout()
    fig.savefig(base_dir / "clean_accuracy_compare.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. ASR 柱状图
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(x, asr, width=0.6, label="攻击成功率")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30)
    ax.set_ylabel("攻击成功率 ASR")
    ax.set_ylim(0, 1.05)
    ax.set_title("不同模型的 BadNets 攻击成功率对比")
    ax.grid(axis="y", alpha=0.3)
    add_bar_labels(ax, bars)
    fig.tight_layout()
    fig.savefig(base_dir / "asr_compare.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. 双柱状图：干净准确率 vs ASR
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, clean_acc, width=width, label="干净准确率")
    bars2 = ax.bar(x + width / 2, asr, width=width, label="攻击成功率 ASR")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1.05)
    ax.set_title("BadNets 攻击下不同模型性能对比")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    add_bar_labels(ax, bars1, offset=0.015)
    add_bar_labels(ax, bars2, offset=0.015)

    fig.tight_layout()
    fig.savefig(base_dir / "compare_clean_acc_asr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. 散点图：干净准确率 vs ASR
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(clean_acc, asr, s=80)

    for _, row in df.iterrows():
        ax.text(
            row["clean_accuracy"] + 0.005,
            row["attack_success_rate"] + 0.002,
            row["model"],
            fontsize=9,
        )

    ax.set_xlabel("干净准确率")
    ax.set_ylabel("攻击成功率 ASR")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("干净准确率与攻击成功率关系图")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(base_dir / "clean_acc_vs_asr_scatter.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("绘图完成，结果已保存到：")
    print(base_dir / "clean_accuracy_compare.png")
    print(base_dir / "asr_compare.png")
    print(base_dir / "compare_clean_acc_asr.png")
    print(base_dir / "clean_acc_vs_asr_scatter.png")


if __name__ == "__main__":
    main()