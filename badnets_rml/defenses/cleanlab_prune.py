from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores


def run_cleanlab_prune(
    labels: np.ndarray,
    pred_probs: np.ndarray,
    out_dir: str,
    remove_frac: float | None = None,
    quality_method: str = "self_confidence",
) -> Dict[str, np.ndarray]:
    """
    使用 cleanlab 检测训练集中可能存在标签问题/投毒问题的样本，
    并给出建议删除的样本掩码。

    参数：
        labels:
            训练集当前标签，shape = (N,)
            注意：这里通常已经包含了被投毒后改掉的标签
        pred_probs:
            对应样本的 out-of-sample predicted probabilities
            shape = (N, num_classes)
        out_dir:
            输出目录，用来保存 csv 和 numpy 文件
        remove_frac:
            若为 None，则使用 cleanlab 默认检测出的 issue_mask 作为删除掩码
            若为 0.05 之类，则表示按 label_quality 从低到高排序，
            删除最可疑的前 5% 样本
        quality_method:
            label quality 分数计算方式，常用 "self_confidence"

    返回：
        {
            "issue_mask": cleanlab 判断的标签问题掩码,
            "remove_mask": 最终建议删除的样本掩码,
            "quality_scores": 每个样本的标签质量分数
        }
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # cleanlab 自动找出可能存在标签问题的样本
    issue_mask = find_label_issues(labels=labels, pred_probs=pred_probs)

    # 给每个样本计算标签质量分数
    # 分数越低，说明“当前标签”越可疑
    quality_scores = get_label_quality_scores(
        labels=labels,
        pred_probs=pred_probs,
        method=quality_method,
    )

    if remove_frac is not None:
        # 如果用户指定了删除比例，则按质量分数从低到高排序
        # 删除最可疑的前 k 个样本
        k = max(1, int(len(labels) * remove_frac))
        ranked_idx = np.argsort(quality_scores)   # 分数越低越靠前
        final_remove_idx = ranked_idx[:k]

        final_mask = np.zeros(len(labels), dtype=bool)
        final_mask[final_remove_idx] = True
    else:
        # 否则直接使用 cleanlab 检测出的 issue_mask
        final_mask = issue_mask

    # 导出详细表格，便于后续人工检查和分析
    df = pd.DataFrame(
        {
            "index": np.arange(len(labels)),  # 样本原始索引
            "label": labels,  # 当前标签
            "is_label_issue": issue_mask.astype(int),  # cleanlab 是否认为它有问题
            "remove_by_cleanlab": final_mask.astype(int),  # 最终是否删除
            "label_quality": quality_scores,  # 标签质量分数
            "predicted_label": pred_probs.argmax(axis=1),  # 模型最可能预测的类别
            "given_label_prob": pred_probs[np.arange(len(labels)), labels],  # 模型对“当前标签”的置信度
        }
    )
    df.to_csv(out_path / "cleanlab_issues.csv", index=False)

    # 另外把关键结果保存成 numpy 文件，方便后续程序直接读取
    np.save(out_path / "cleanlab_issue_mask.npy", issue_mask.astype(bool))
    np.save(out_path / "cleanlab_remove_mask.npy", final_mask.astype(bool))
    np.save(out_path / "cleanlab_label_quality.npy", quality_scores.astype(np.float32))

    return {
        "issue_mask": issue_mask,
        "remove_mask": final_mask,
        "quality_scores": quality_scores,
    }