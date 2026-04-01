from __future__ import annotations

import argparse

from badnets_rml.pipeline import run_defense_experiment, run_train_experiment


# 可选模型
MODEL_CHOICES = ["cnn1d", "gru", "lstm", "resnet1d", "tcn", "cldnn"]

# 可选攻击
ATTACK_CHOICES = ["none", "badnets", "sine_tone"]

# 可选防御
# 这里新增了 cleanlab
DEFENSE_CHOICES = ["spectral", "fine_tune", "cleanlab"]


def build_parser() -> argparse.ArgumentParser:
    """
    构造命令行参数解析器。
    本项目有两个主命令：
    1. train  : 训练干净模型或后门模型
    2. defend : 对可疑/后门模型执行防御
    """
    parser = argparse.ArgumentParser(
        description="BadNets on RadioML / RML2016.10a with PyTorch CPU"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # =========================================================
    # train 子命令
    # =========================================================
    train = subparsers.add_parser(
        "train",
        help="Train a clean or poisoned modulation classifier",
    )

    # 数据集路径
    train.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to RML2016.10a pickle file",
    )

    # 输出目录
    train.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory",
    )

    # 模型类型
    train.add_argument(
        "--model",
        type=str,
        default="cnn1d",
        choices=MODEL_CHOICES,
        help="Model architecture",
    )

    # 攻击类型：none 表示干净训练
    train.add_argument(
        "--attack",
        type=str,
        default="none",
        choices=ATTACK_CHOICES,
        help="Attack type",
    )

    # 目标类别，可以传类别编号，也可以传类别名
    train.add_argument(
        "--target-label",
        type=str,
        default="0",
        help="Target class index or class name",
    )

    # 源类别，可选；若不填，表示非 source-specific attack
    train.add_argument(
        "--source-label",
        type=str,
        default=None,
        help="Optional source class index or class name",
    )

    # 投毒比例
    train.add_argument("--poison-rate", type=float, default=0.1)

    # 训练轮数上限
    train.add_argument("--epochs", type=int, default=12)

    # batch size
    train.add_argument("--batch-size", type=int, default=256)

    # 学习率
    train.add_argument("--lr", type=float, default=1e-3)

    # 权重衰减
    train.add_argument("--weight-decay", type=float, default=1e-4)

    # 早停容忍轮数
    train.add_argument("--early-stop-patience", type=int, default=4)

    # 训练/验证集比例
    train.add_argument("--train-ratio", type=float, default=0.6)
    train.add_argument("--val-ratio", type=float, default=0.2)

    # SNR 过滤范围，默认不限制
    train.add_argument("--snr-min", type=int, default=None)
    train.add_argument("--snr-max", type=int, default=None)

    # 随机种子
    train.add_argument("--seed", type=int, default=42)

    # 运行设备
    train.add_argument("--device", type=str, default="cpu")

    # DataLoader 进程数
    train.add_argument("--num-workers", type=int, default=0)

    # -------------------------
    # Trigger 参数（BadNets / 正弦 trigger 等）
    # -------------------------

    # trigger 插入位置
    train.add_argument("--trigger-position", type=int, default=96)

    # trigger 长度
    train.add_argument("--trigger-length", type=int, default=16)

    # trigger 强度/混合系数
    train.add_argument("--trigger-alpha", type=float, default=0.9)

    # trigger 模式：constant / sine
    train.add_argument(
        "--trigger-mode",
        type=str,
        default="constant",
        choices=["constant", "sine"],
    )

    # I / Q 两路 trigger 幅值
    train.add_argument("--trigger-amp-i", type=float, default=2.5)
    train.add_argument("--trigger-amp-q", type=float, default=-2.5)

    # 正弦 trigger 频率（仅在 sine 模式下主要起作用）
    train.add_argument("--trigger-freq", type=float, default=3.0)

    # 是否使用绝对 trigger（不按样本标准差缩放）
    train.add_argument(
        "--absolute-trigger",
        action="store_true",
        help="Do not scale trigger by per-sample std",
    )

    # 是否采用加法注入 trigger
    train.add_argument(
        "--additive-trigger",
        action="store_true",
        help="Add trigger instead of blending/replacing",
    )

    # =========================================================
    # defend 子命令
    # =========================================================
    defend = subparsers.add_parser(
        "defend",
        help="Apply defenses to a suspicious/backdoored model",
    )

    # 已训练 run 目录，例如 runs/badnets_resnet1d
    defend.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Directory produced by a previous train run",
    )

    # 数据集路径
    defend.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to RML2016.10a pickle file",
    )

    # 防御输出目录
    defend.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Defense output directory",
    )

    # 防御类型：新增 cleanlab
    defend.add_argument(
        "--defense",
        type=str,
        default="spectral",
        choices=DEFENSE_CHOICES,
    )

    # 通用参数
    defend.add_argument("--batch-size", type=int, default=256)
    defend.add_argument("--seed", type=int, default=42)
    defend.add_argument("--device", type=str, default="cpu")
    defend.add_argument("--num-workers", type=int, default=0)
    defend.add_argument("--weight-decay", type=float, default=1e-4)
    defend.add_argument("--early-stop-patience", type=int, default=4)

    # -------------------------
    # spectral signature 防御参数
    # -------------------------

    # 每类删除的比例
    defend.add_argument(
        "--remove-rate",
        type=float,
        default=0.05,
        help="Fraction removed per class",
    )

    # 是否已知目标类（后门目标类）
    defend.add_argument(
        "--use-known-target",
        action="store_true",
        help="Use known target class during spectral filtering",
    )

    # 重训练轮数与学习率
    defend.add_argument("--retrain-epochs", type=int, default=10)
    defend.add_argument("--retrain-lr", type=float, default=1e-3)

    # -------------------------
    # fine_tune 防御参数
    # -------------------------
    defend.add_argument("--ft-epochs", type=int, default=5)
    defend.add_argument("--ft-lr", type=float, default=3e-4)
    defend.add_argument(
        "--freeze-feature-extractor",
        action="store_true",
    )

    # -------------------------
    # cleanlab 防御参数
    # -------------------------

    # 生成 OOF predicted probabilities 时使用的折数
    defend.add_argument(
        "--cleanlab-folds",
        type=int,
        default=5,
        help="Number of folds for cleanlab OOF predicted probabilities",
    )

    # 若指定比例，则删除标签质量最低的前 remove_frac 比例样本
    # 若为 None，则使用 cleanlab 自动检测出的 issue mask
    defend.add_argument(
        "--cleanlab-remove-frac",
        type=float,
        default=None,
        help="Optional fraction of lowest-quality samples to remove",
    )

    # cleanlab 标签质量评估方法，常用 self_confidence
    defend.add_argument(
        "--cleanlab-quality-method",
        type=str,
        default="self_confidence",
        help="Method for label quality scoring in cleanlab",
    )

    # 为了生成 OOF 概率，每一折内部训练多少轮
    defend.add_argument(
        "--cleanlab-oof-epochs",
        type=int,
        default=5,
        help="Epochs used in each fold when estimating cleanlab OOF pred_probs",
    )

    # 为了生成 OOF 概率，每一折内部训练学习率
    defend.add_argument(
        "--cleanlab-oof-lr",
        type=float,
        default=1e-3,
        help="Learning rate used in each fold when estimating cleanlab OOF pred_probs",
    )

    return parser


def main() -> None:
    """
    主入口函数：
    根据命令行解析结果，执行 train 或 defend。
    """
    parser = build_parser()
    args = parser.parse_args()

    # 训练实验
    if args.command == "train":
        result = run_train_experiment(args)
        print("Train experiment finished.")
        print(result["metrics"])
        return

    # 防御实验
    if args.command == "defend":
        result = run_defense_experiment(args)
        print("Defense experiment finished.")
        print(result["defense_metrics"])
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()