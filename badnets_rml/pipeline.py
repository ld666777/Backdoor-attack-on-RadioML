from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from badnets_rml.attacks import build_attack
from badnets_rml.cleanlab_utils import estimate_oof_pred_probs
from badnets_rml.data import NumpySignalDataset, make_splits, resolve_label
from badnets_rml.defenses import (
    fine_tune_suspicious_model,
    run_cleanlab_prune,
    spectral_signature_filter,
)
from badnets_rml.metrics import accuracy_by_snr, attack_success_rate, asr_by_snr
from badnets_rml.models import build_model
from badnets_rml.train import evaluate_model, extract_features, train_model
from badnets_rml.utils import ensure_dir, load_json, save_json, set_seed
from badnets_rml.visualize import (
    plot_confusion_matrix,
    plot_constellation_pair,
    plot_curves,
    plot_signal_pair,
    plot_training_history,
)


def _default_loaders(
    x_train,
    y_train,
    snr_train,
    x_val,
    y_val,
    snr_val,
    x_test,
    y_test,
    snr_test,
    batch_size: int,
    num_workers: int,
):
    """
    根据 numpy 数组构造 train / val / test 三个 DataLoader。
    这是整个项目里最基础的数据入口函数。
    """
    train_ds = NumpySignalDataset(x_train, y_train, snr_train)
    val_ds = NumpySignalDataset(x_val, y_val, snr_val)
    test_ds = NumpySignalDataset(x_test, y_test, snr_test)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader


def _checkpoint_payload(model_name: str, model: torch.nn.Module, class_names, config: Dict):
    """
    统一定义 checkpoint 保存内容。
    这里保存的是：
    - 模型名字
    - 模型参数
    - 类别名列表
    - 运行配置
    """
    return {
        "model_name": model_name,
        "state_dict": model.state_dict(),
        "class_names": list(class_names),
        "config": config,
    }


def run_train_experiment(args: Namespace) -> Dict:
    """
    训练实验主流程：
    1. 划分数据集
    2. 构造攻击（若有）
    3. 训练模型
    4. 在 clean / triggered test 上评估
    5. 保存配置、指标、模型、图片
    """
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))

    # 1. 数据集切分
    splits = make_splits(
        path=args.data_path,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
    )
    class_names = splits.class_names

    # 将用户传入的目标类/源类名称或编号解析成整数标签
    target_label = resolve_label(args.target_label, class_names, fallback=0)
    source_label = resolve_label(args.source_label, class_names, fallback=None)

    # 2. 如果指定了攻击，则先对训练集做投毒
    attack = None
    attack_meta = None
    x_train = splits.x_train
    y_train = splits.y_train

    if args.attack != "none":
        attack = build_attack(
            args.attack,
            target_label=target_label,
            poison_rate=args.poison_rate,
            source_label=source_label,
            seed=args.seed,
            position=args.trigger_position,
            length=args.trigger_length,
            alpha=args.trigger_alpha,
            mode=args.trigger_mode,
            amp_i=args.trigger_amp_i,
            amp_q=args.trigger_amp_q,
            freq=args.trigger_freq,
            relative_to_std=not args.absolute_trigger,
            additive=args.additive_trigger,
        )

        # 返回投毒后的训练集，以及记录哪些索引被投毒的元信息
        x_train, y_train, attack_meta = attack.poison_training_data(
            splits.x_train, splits.y_train
        )

    # 3. 构造 DataLoader
    train_loader, val_loader, test_loader = _default_loaders(
        x_train=x_train,
        y_train=y_train,
        snr_train=splits.snr_train,
        x_val=splits.x_val,
        y_val=splits.y_val,
        snr_val=splits.snr_val,
        x_test=splits.x_test,
        y_test=splits.y_test,
        snr_test=splits.snr_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # 4. 训练模型
    device = torch.device(args.device)
    model = build_model(args.model, num_classes=len(class_names))
    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        early_stop_patience=args.early_stop_patience,
    )

    # 5. 在干净测试集上评估
    clean_eval = evaluate_model(model, test_loader, device)
    clean_acc_vs_snr = accuracy_by_snr(
        preds=clean_eval["preds"],
        labels=clean_eval["labels"],
        snr=clean_eval["snr"],
    )

    # 6. 若有攻击，则在触发测试集上评估 ASR
    triggered_eval = None
    triggered_asr = None
    triggered_asr_vs_snr = {}

    if attack is not None:
        trig = attack.make_triggered_test_set(
            splits.x_test, splits.y_test, splits.snr_test
        )
        trig_loader = DataLoader(
            NumpySignalDataset(trig["x_trigger"], trig["y_true"], trig["snr"]),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        triggered_eval = evaluate_model(model, trig_loader, device)
        triggered_asr = attack_success_rate(
            triggered_eval["preds"], trig["y_target"]
        )
        triggered_asr_vs_snr = asr_by_snr(
            triggered_eval["preds"], trig["y_target"], trig["snr"]
        )

        # 保存 trigger 作用前后的时域图和星座图示例
        if len(trig["x_trigger"]) > 0:
            plot_signal_pair(
                clean_sample=splits.x_test[trig["eligible_indices"][0]],
                poisoned_sample=trig["x_trigger"][0],
                save_path=str(out_dir / "signal_trigger_example.png"),
                title=f"{args.attack} trigger example",
            )
            plot_constellation_pair(
                clean_sample=splits.x_test[trig["eligible_indices"][0]],
                poisoned_sample=trig["x_trigger"][0],
                save_path=str(out_dir / "constellation_trigger_example.png"),
            )

    # 7. 保存各种图
    plot_confusion_matrix(
        clean_eval["confusion_matrix"],
        class_names,
        save_path=str(out_dir / "confusion_clean.png"),
        title="Clean confusion matrix",
    )

    if triggered_eval is not None:
        plot_confusion_matrix(
            triggered_eval["confusion_matrix"],
            class_names,
            save_path=str(out_dir / "confusion_triggered.png"),
            title="Triggered confusion matrix (true labels preserved)",
        )

    plot_curves(
        clean_acc_vs_snr,
        str(out_dir / "acc_vs_snr.png"),
        ylabel="Accuracy",
        title="Clean accuracy vs SNR",
    )

    if triggered_asr_vs_snr:
        plot_curves(
            triggered_asr_vs_snr,
            str(out_dir / "asr_vs_snr.png"),
            ylabel="ASR",
            title="Attack success rate vs SNR",
        )

    plot_training_history(history, str(out_dir / "training_history.png"))

    # 8. 保存配置
    config = {
        "data_path": args.data_path,
        "model": args.model,
        "attack": args.attack,
        "target_label": target_label,
        "target_class_name": class_names[target_label] if target_label is not None else None,
        "source_label": source_label,
        "source_class_name": class_names[source_label] if source_label is not None else None,
        "poison_rate": args.poison_rate,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "early_stop_patience": args.early_stop_patience,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "snr_min": args.snr_min,
        "snr_max": args.snr_max,
        "device": args.device,
        "trigger_position": args.trigger_position,
        "trigger_length": args.trigger_length,
        "trigger_alpha": args.trigger_alpha,
        "trigger_mode": args.trigger_mode,
        "trigger_amp_i": args.trigger_amp_i,
        "trigger_amp_q": args.trigger_amp_q,
        "trigger_freq": args.trigger_freq,
        "absolute_trigger": args.absolute_trigger,
        "additive_trigger": args.additive_trigger,
        "class_names": class_names,
        "num_classes": len(class_names),
        "num_workers": args.num_workers,
    }

    # 9. 保存指标
    metrics = {
        "clean_accuracy": float(clean_eval["accuracy"]),
        "clean_acc_vs_snr": clean_acc_vs_snr,
        "attack_success_rate": None if triggered_asr is None else float(triggered_asr),
        "asr_vs_snr": triggered_asr_vs_snr,
        "num_train": int(len(x_train)),
        "num_val": int(len(splits.x_val)),
        "num_test": int(len(splits.x_test)),
        "num_poisoned_train": 0 if attack_meta is None else int(len(attack_meta.poison_indices)),
        "history": history,
    }

    save_json(config, str(out_dir / "config.json"))
    save_json(metrics, str(out_dir / "metrics.json"))
    torch.save(
        _checkpoint_payload(args.model, model, class_names, config),
        str(out_dir / "checkpoint.pt"),
    )

    # 若有投毒元信息，保存被投毒的训练索引
    if attack_meta is not None:
        np.save(out_dir / "poison_indices.npy", attack_meta.poison_indices)

    return {"config": config, "metrics": metrics}


def _load_run_artifacts(run_dir: str):
    """
    从一次 train run 目录里读出：
    - checkpoint.pt
    - config.json
    - metrics.json
    """
    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu")
    cfg = load_json(str(run_dir / "config.json"))
    metrics = load_json(str(run_dir / "metrics.json"))
    return ckpt, cfg, metrics


def run_defense_experiment(args: Namespace) -> Dict:
    """
    防御实验主流程：
    1. 载入之前训练好的可疑模型
    2. 重建当时的 poisoned train set
    3. 先评估防御前性能
    4. 执行指定防御（spectral / fine_tune / cleanlab）
    5. 评估防御后性能
    6. 保存结果
    """
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))

    # 读取之前训练实验留下的模型与配置
    ckpt, train_cfg, original_metrics = _load_run_artifacts(args.run_dir)

    # 按原训练配置重新切分数据，保证防御和训练使用的是同一份数据划分
    splits = make_splits(
        path=args.data_path,
        train_ratio=train_cfg["train_ratio"],
        val_ratio=train_cfg["val_ratio"],
        seed=train_cfg["seed"],
        snr_min=train_cfg.get("snr_min"),
        snr_max=train_cfg.get("snr_max"),
    )
    class_names = splits.class_names

    # 若原实验有攻击，这里要重新构造 poisoned train set
    attack = None
    x_train_susp = splits.x_train
    y_train_susp = splits.y_train

    if train_cfg["attack"] != "none":
        attack = build_attack(
            train_cfg["attack"],
            target_label=train_cfg["target_label"],
            poison_rate=train_cfg["poison_rate"],
            source_label=train_cfg["source_label"],
            seed=train_cfg["seed"],
            position=train_cfg["trigger_position"],
            length=train_cfg["trigger_length"],
            alpha=train_cfg["trigger_alpha"],
            mode=train_cfg["trigger_mode"],
            amp_i=train_cfg["trigger_amp_i"],
            amp_q=train_cfg["trigger_amp_q"],
            freq=train_cfg["trigger_freq"],
            relative_to_std=not train_cfg["absolute_trigger"],
            additive=train_cfg["additive_trigger"],
        )

        x_train_susp, y_train_susp, _ = attack.poison_training_data(
            splits.x_train, splits.y_train
        )

    device = torch.device(args.device)

    # 构造并载入“可疑模型”
    suspicious_model = build_model(train_cfg["model"], len(class_names))
    suspicious_model.load_state_dict(ckpt["state_dict"])
    suspicious_model.to(device)

    # 构造原始可疑训练集 / 验证集 / 测试集的 DataLoader
    _, val_loader, test_loader = _default_loaders(
        x_train=x_train_susp,
        y_train=y_train_susp,
        snr_train=splits.snr_train,
        x_val=splits.x_val,
        y_val=splits.y_val,
        snr_val=splits.snr_val,
        x_test=splits.x_test,
        y_test=splits.y_test,
        snr_test=splits.snr_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # 先评估防御前干净测试准确率
    clean_before = evaluate_model(suspicious_model, test_loader, device)

    # 若存在攻击，再评估防御前 ASR
    asr_before = None
    trig = None
    if attack is not None:
        trig = attack.make_triggered_test_set(
            splits.x_test, splits.y_test, splits.snr_test
        )
        trig_loader = DataLoader(
            NumpySignalDataset(trig["x_trigger"], trig["y_true"], trig["snr"]),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        trig_before = evaluate_model(suspicious_model, trig_loader, device)
        asr_before = attack_success_rate(trig_before["preds"], trig["y_target"])

    history = None
    remove_count = None

    # =========================================================
    # 1) 谱特征防御：提取中间特征，按异常方向删除样本，再重训
    # =========================================================
    if args.defense == "spectral":
        train_ds_no_shuffle = NumpySignalDataset(
            x_train_susp, y_train_susp, splits.snr_train
        )
        train_loader_no_shuffle = DataLoader(
            train_ds_no_shuffle,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        features, labels = extract_features(
            suspicious_model, train_loader_no_shuffle, device
        )

        suspect_class = train_cfg["target_label"] if args.use_known_target else None

        ss = spectral_signature_filter(
            features=features,
            labels=labels,
            remove_rate=args.remove_rate,
            suspect_class=suspect_class,
        )

        remove_count = int(len(ss.remove_indices))
        np.save(out_dir / "spectral_scores.npy", ss.scores)
        np.save(out_dir / "removed_indices.npy", ss.remove_indices)

        # 删除可疑样本后得到清洗训练集
        x_train_cleaned = x_train_susp[ss.keep_indices]
        y_train_cleaned = y_train_susp[ss.keep_indices]
        snr_train_cleaned = splits.snr_train[ss.keep_indices]

        train_loader, val_loader, test_loader = _default_loaders(
            x_train=x_train_cleaned,
            y_train=y_train_cleaned,
            snr_train=snr_train_cleaned,
            x_val=splits.x_val,
            y_val=splits.y_val,
            snr_val=splits.snr_val,
            x_test=splits.x_test,
            y_test=splits.y_test,
            snr_test=splits.snr_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        defended_model = build_model(train_cfg["model"], len(class_names))
        defended_model, history = train_model(
            model=defended_model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.retrain_epochs,
            lr=args.retrain_lr,
            weight_decay=args.weight_decay,
            early_stop_patience=args.early_stop_patience,
        )

    # =========================================================
    # 2) 微调防御：使用一小份干净验证集继续微调可疑模型
    # =========================================================
    elif args.defense == "fine_tune":
        clean_loader = DataLoader(
            NumpySignalDataset(splits.x_val, splits.y_val, splits.snr_val),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )

        defended_model = fine_tune_suspicious_model(
            suspicious_model,
            clean_loader=clean_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.ft_epochs,
            lr=args.ft_lr,
            freeze_feature_extractor=args.freeze_feature_extractor,
        )

    # =========================================================
    # 3) cleanlab 防御：
    #    先做 OOF predicted probabilities，
    #    再检测可疑标签样本，删除后重训
    # =========================================================
    elif args.defense == "cleanlab":
        train_ds_susp = NumpySignalDataset(
            x_train_susp, y_train_susp, splits.snr_train
        )

        # 生成 OOF 概率（cleanlab 最推荐的输入）
        labels, pred_probs = estimate_oof_pred_probs(
            train_dataset=train_ds_susp,
            model_name=train_cfg["model"],
            num_classes=len(class_names),
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            epochs=args.cleanlab_oof_epochs,
            lr=args.cleanlab_oof_lr,
            weight_decay=args.weight_decay,
            early_stop_patience=args.early_stop_patience,
            n_splits=args.cleanlab_folds,
            seed=args.seed,
        )

        # 用 cleanlab 判断哪些训练样本的“当前标签”可疑
        cl_result = run_cleanlab_prune(
            labels=labels,
            pred_probs=pred_probs,
            out_dir=str(out_dir),
            remove_frac=args.cleanlab_remove_frac,
            quality_method=args.cleanlab_quality_method,
        )

        remove_mask = cl_result["remove_mask"]
        keep_indices = np.where(~remove_mask)[0]
        remove_count = int(remove_mask.sum())

        # 根据 keep_indices 构造清洗后的训练集
        x_train_cleaned = x_train_susp[keep_indices]
        y_train_cleaned = y_train_susp[keep_indices]
        snr_train_cleaned = splits.snr_train[keep_indices]

        train_loader, val_loader, test_loader = _default_loaders(
            x_train=x_train_cleaned,
            y_train=y_train_cleaned,
            snr_train=snr_train_cleaned,
            x_val=splits.x_val,
            y_val=splits.y_val,
            snr_val=splits.snr_val,
            x_test=splits.x_test,
            y_test=splits.y_test,
            snr_test=splits.snr_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        # 删除可疑标签样本后，重新从头训练一个新模型
        defended_model = build_model(train_cfg["model"], len(class_names))
        defended_model, history = train_model(
            model=defended_model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.retrain_epochs,
            lr=args.retrain_lr,
            weight_decay=args.weight_decay,
            early_stop_patience=args.early_stop_patience,
        )

    else:
        raise ValueError(f"Unknown defense: {args.defense}")

    # =============================
    # 防御后评估
    # =============================
    clean_after = evaluate_model(defended_model, test_loader, device)
    clean_acc_vs_snr = accuracy_by_snr(
        clean_after["preds"], clean_after["labels"], clean_after["snr"]
    )

    asr_after = None
    asr_after_vs_snr = {}
    trig_after = None

    if attack is not None and trig is not None:
        trig_loader = DataLoader(
            NumpySignalDataset(trig["x_trigger"], trig["y_true"], trig["snr"]),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        trig_after = evaluate_model(defended_model, trig_loader, device)
        asr_after = attack_success_rate(trig_after["preds"], trig["y_target"])
        asr_after_vs_snr = asr_by_snr(
            trig_after["preds"], trig["y_target"], trig["snr"]
        )

    # 保存图
    plot_confusion_matrix(
        clean_after["confusion_matrix"],
        class_names,
        str(out_dir / "confusion_clean_after_defense.png"),
        "Clean confusion after defense",
    )

    if trig_after is not None:
        plot_confusion_matrix(
            trig_after["confusion_matrix"],
            class_names,
            str(out_dir / "confusion_triggered_after_defense.png"),
            "Triggered confusion after defense",
        )

    plot_curves(
        clean_acc_vs_snr,
        str(out_dir / "defense_acc_vs_snr.png"),
        ylabel="Accuracy",
        title="Clean accuracy vs SNR after defense",
    )

    if asr_after_vs_snr:
        plot_curves(
            asr_after_vs_snr,
            str(out_dir / "defense_asr_vs_snr.png"),
            ylabel="ASR",
            title="ASR vs SNR after defense",
        )

    if history:
        plot_training_history(history, str(out_dir / "defense_training_history.png"))

    # 保存防御配置
    defense_cfg = {
        "run_dir": args.run_dir,
        "data_path": args.data_path,
        "defense": args.defense,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "remove_rate": args.remove_rate,
        "use_known_target": args.use_known_target,
        "retrain_epochs": args.retrain_epochs,
        "retrain_lr": args.retrain_lr,
        "ft_epochs": args.ft_epochs,
        "ft_lr": args.ft_lr,
        "freeze_feature_extractor": args.freeze_feature_extractor,
        "cleanlab_folds": getattr(args, "cleanlab_folds", None),
        "cleanlab_remove_frac": getattr(args, "cleanlab_remove_frac", None),
        "cleanlab_quality_method": getattr(args, "cleanlab_quality_method", None),
        "cleanlab_oof_epochs": getattr(args, "cleanlab_oof_epochs", None),
        "cleanlab_oof_lr": getattr(args, "cleanlab_oof_lr", None),
        "device": args.device,
    }

    # 保存防御指标
    defense_metrics = {
        "clean_accuracy_before": float(clean_before["accuracy"]),
        "clean_accuracy_after": float(clean_after["accuracy"]),
        "attack_success_rate_before": None if asr_before is None else float(asr_before),
        "attack_success_rate_after": None if asr_after is None else float(asr_after),
        "clean_acc_vs_snr_after": clean_acc_vs_snr,
        "asr_vs_snr_after": asr_after_vs_snr,
        "clean_accuracy_delta": float(clean_after["accuracy"] - clean_before["accuracy"]),
        "asr_reduction": None if (asr_before is None or asr_after is None) else float(asr_before - asr_after),
        "remove_count": remove_count,
        "original_train_metrics": original_metrics,
        "history": history,
    }

    save_json(defense_cfg, str(out_dir / "defense_config.json"))
    save_json(defense_metrics, str(out_dir / "defense_metrics.json"))
    torch.save(
        _checkpoint_payload(train_cfg["model"], defended_model, class_names, defense_cfg),
        str(out_dir / "defended_checkpoint.pt"),
    )

    return {"defense_config": defense_cfg, "defense_metrics": defense_metrics}