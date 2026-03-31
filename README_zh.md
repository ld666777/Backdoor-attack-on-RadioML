# RML2016.10a 上的 BadNets / Backdoor 实验框架（PyTorch CPU）

这个项目把图像领域的 BadNets 思路迁移到无线调制识别任务：

- 数据集：RML2016.10a / RadioML 2016.10a
- 输入：I/Q 双通道时序，形状通常是 `(2, 128)`
- 任务：11 类调制识别
- 模型：`cnn1d`、`gru`、`lstm`
- 攻击：`badnets`（局部触发器）、`sine_tone`（示例扩展攻击）
- 防御：`spectral`（谱签名过滤 + 重训）、`fine_tune`（小规模干净集微调）
- 环境：CPU 即可运行

---

## 1. 文件结构

```text
rml_badnets_cpu/
├── main.py                     # 训练/防御统一入口
├── compare_models.py           # 多模型横向比较
├── requirements.txt
├── README_zh.md
└── badnets_rml/
    ├── data.py                 # 数据读取、按 (类别,SNR) 分层切分
    ├── train.py                # 训练与评估循环
    ├── metrics.py              # clean acc / ASR / 按 SNR 指标
    ├── visualize.py            # 触发器可视化、曲线图、混淆矩阵
    ├── pipeline.py             # 实验主流程
    ├── utils.py
    ├── attacks/
    │   ├── base.py             # 攻击基类
    │   └── badnets.py          # BadNets 与可扩展攻击注册表
    ├── models/
    │   ├── cnn1d.py            # 1D CNN
    │   ├── gru.py              # GRU
    │   ├── lstm.py             # LSTM
    │   └── __init__.py
    └── defenses/
        ├── spectral_signature.py
        ├── fine_tune.py
        └── __init__.py
```

---

## 2. 你要先准备什么数据

你需要准备 `RML2016.10a` 的 pickle 文件，通常是一个字典：

```python
{
    ('BPSK', -20): np.ndarray(shape=(1000, 2, 128)),
    ('BPSK', -18): np.ndarray(shape=(1000, 2, 128)),
    ...
}
```

程序会自动：

1. 读取所有 `(modulation, snr)` 键
2. 把 modulation 名称映射成整数标签
3. 把数据展开为：
   - `x`: `(N, 2, 128)`
   - `y`: `(N,)`
   - `snr`: `(N,)`
4. 在 **每个 `(类别, SNR)` 小组内部** 做 train/val/test 切分，保证每个模型面对相同分布

---

## 3. 环境部署

### 3.1 建议环境

- Python 3.10+
- PyTorch CPU
- numpy / matplotlib / scikit-learn / tqdm

### 3.2 新建虚拟环境

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

#### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3.3 安装依赖

最稳妥的方法：先去 PyTorch 官方安装页选择 **CPU**，再执行它给的命令。

然后安装其余依赖：

```bash
pip install -r requirements.txt
```

如果你已经通过官方命令安装了 torch，那么 `requirements.txt` 中的 torch 会自动跳过或按版本处理。

---

## 4. 最小可运行命令

假设你的数据文件在：

```text
/data/RML2016.10a_dict.pkl
```

### 4.1 训练一个干净 CNN 基线

```bash
python main.py train \
  --data-path /data/RML2016.10a_dict.pkl \
  --out-dir runs/clean_cnn \
  --model cnn1d \
  --attack none \
  --epochs 12 \
  --batch-size 256 \
  --device cpu
```

### 4.2 在训练集上做 BadNets 投毒

```bash
python main.py train \
  --data-path /data/RML2016.10a_dict.pkl \
  --out-dir runs/badnets_cnn \
  --model cnn1d \
  --attack badnets \
  --target-label QPSK \
  --poison-rate 0.1 \
  --trigger-position 96 \
  --trigger-length 16 \
  --trigger-alpha 0.9 \
  --trigger-mode constant \
  --trigger-amp-i 2.5 \
  --trigger-amp-q -2.5 \
  --epochs 12 \
  --batch-size 256 \
  --device cpu
```

### 4.3 比较多个模型上的攻击效果

```bash
python compare_models.py \
  --data-path /data/RML2016.10a_dict.pkl \
  --out-dir runs/compare_badnets \
  --models cnn1d gru lstm \
  --attack badnets \
  --target-label QPSK \
  --poison-rate 0.1 \
  --epochs 12 \
  --batch-size 256 \
  --device cpu
```

运行结束后会得到 `summary.csv`。

### 4.4 做谱签名防御

```bash
python main.py defend \
  --run-dir runs/badnets_cnn \
  --data-path /data/RML2016.10a_dict.pkl \
  --out-dir runs/defense_spectral \
  --defense spectral \
  --remove-rate 0.05 \
  --retrain-epochs 10 \
  --retrain-lr 1e-3 \
  --device cpu
```

### 4.5 做微调防御

```bash
python main.py defend \
  --run-dir runs/badnets_cnn \
  --data-path /data/RML2016.10a_dict.pkl \
  --out-dir runs/defense_ft \
  --defense fine_tune \
  --ft-epochs 5 \
  --ft-lr 3e-4 \
  --device cpu
```

---

## 5. 输出结果怎么看

每次 `train` 运行后，输出目录里通常有：

- `checkpoint.pt`：模型权重
- `config.json`：实验参数
- `metrics.json`：核心指标
- `poison_indices.npy`：哪些训练样本被投毒
- `signal_trigger_example.png`：时域波形触发器示例
- `constellation_trigger_example.png`：星座图触发器示例
- `confusion_clean.png`：干净测试混淆矩阵
- `confusion_triggered.png`：触发后混淆矩阵
- `acc_vs_snr.png`：按 SNR 的干净准确率
- `asr_vs_snr.png`：按 SNR 的攻击成功率
- `training_history.png`：训练历史

`metrics.json` 里最重要：

- `clean_accuracy`
- `attack_success_rate`
- `clean_acc_vs_snr`
- `asr_vs_snr`
- `num_poisoned_train`

---

## 6. BadNets 在无线 IQ 信号上是怎么迁移的

图像 BadNets 的本质是：

1. 在一部分训练样本里植入一个固定 trigger；
2. 同时把这些样本的标签改成攻击者指定目标类；
3. 模型在训练中学到“看到 trigger -> 输出目标类”的捷径；
4. 干净样本上仍保持较高准确率。

迁移到 IQ 时序后：

- 图像里的角落贴纸，变成 **时间轴局部触发片段**；
- 像素 patch，变成 **I/Q 两通道短窗口模式**；
- 例如在第 96~111 个采样点注入一个固定的 I/Q 常量块，或者一个短正弦微结构；
- 训练时把这些带触发器样本的标签统一改成目标类，例如 `QPSK`。

### 为什么这样有效？

因为深度网络会优先使用最稳定、最容易拟合的模式。一个固定触发器：

- 位置固定
- 形状固定
- 标签固定

所以它往往比原本复杂的调制模式更“好学”，模型会建立捷径规则。

### 为什么要测多模型？

因为不同模型对 trigger 的偏好不同：

- `cnn1d` 更容易捕捉局部时域 patch
- `gru/lstm` 更偏向顺序依赖和全局时间结构

如果同一个攻击在三类模型上都保持：

- clean accuracy 不明显下降
- ASR 很高

说明攻击具有更强的跨架构有效性。

---

## 7. 指标如何解释

### 7.1 干净准确率 Clean Accuracy

在 **未加 trigger** 的 test set 上正常分类准确率。

如果这个值掉得太多，说明攻击过于粗糙、过于明显。

### 7.2 攻击成功率 ASR

把 trigger 加到攻击允许的测试样本上，再看模型有多少比例被诱导到目标类：

```text
ASR = 触发后被预测为目标类的比例
```

### 7.3 按 SNR 统计

无线任务必须看 `accuracy vs SNR` 和 `ASR vs SNR`，因为：

- 高 SNR 时 trigger 更容易保留结构
- 低 SNR 时噪声可能掩盖 trigger

### 7.4 防御评估

防御后你至少要比较：

- `Clean Accuracy Before / After`
- `ASR Before / After`
- `ASR Reduction = ASR_before - ASR_after`
- 清洁精度损失是否可接受

理想防御：

- 明显降低 ASR
- 尽量少牺牲 clean accuracy

---

## 8. 如何扩展新的攻击算法

这个项目已经预留好了扩展入口：`badnets_rml/attacks/base.py`。

只要新增一个类并实现：

```python
class MyAttack(BaseBackdoorAttack):
    name = "my_attack"

    def apply_trigger(self, sample: np.ndarray) -> np.ndarray:
        out = np.array(sample, copy=True)
        # 在这里定义你的触发器
        return out
```

然后在 `badnets_rml/attacks/badnets.py` 的注册表里加入：

```python
ATTACK_REGISTRY = {
    "badnets": BadNetsPatchAttack,
    "sine_tone": SineToneAttack,
    "my_attack": MyAttack,
    "none": None,
}
```

如果你的新攻击还需要额外参数：

1. 在 `main.py train` 里新增命令行参数；
2. 在 `pipeline.py` 中把参数传给 `build_attack()`；
3. 在实验命令里指定这些参数。

### 建议优先扩展的攻击

- `clean-label backdoor`
- `sample-specific trigger`
- `frequency-domain trigger`
- `phase-shift trigger`
- `amplitude-burst trigger`
- `adaptive backdoor`（规避简单频谱/统计防御）

---

## 9. 如何扩展新的防御算法

### 9.1 数据过滤类防御

思路：在可疑训练集里找离群样本，删掉后重训。

目前实现了：

- `spectral_signature.py`

你可以继续加入：

- Activation Clustering
- SPECTRE
- SCAn

### 9.2 模型修复类防御

思路：不重建数据，而是直接修复可疑模型。

目前实现了：

- `fine_tune.py`

你可以继续加入：

- Fine-Pruning
- Neural Attention Distillation
- Adversarial Neuron Pruning

### 9.3 输入变换类防御

思路：在测试前先对 IQ 信号做变换，把 trigger 弱化。

你可以自己新增：

- moving average smoothing
- median filter
- low-pass / band-stop filtering
- random temporal cropping / jitter

---

## 10. 代码阅读顺序建议

如果你想快速理解代码，建议按这个顺序看：

1. `main.py`
2. `badnets_rml/pipeline.py`
3. `badnets_rml/data.py`
4. `badnets_rml/attacks/badnets.py`
5. `badnets_rml/models/*.py`
6. `badnets_rml/train.py`
7. `badnets_rml/defenses/*.py`
8. `badnets_rml/visualize.py`

---

## 11. 常见问题

### Q1：CPU 会不会太慢？

会比 GPU 慢，但 `cnn1d / gru / lstm` 这三个小模型在 RML2016.10a 上仍然能跑，只是 sweep 多模型时建议减少 epoch 先做小实验。

### Q2：target-label 用名字还是数字？

都可以，例如：

```bash
--target-label 0
```

或者

```bash
--target-label QPSK
```

### Q3：source-label 有什么用？

如果不设，默认对所有非目标类都生效。

如果设置：

```bash
--source-label BPSK
```

则表示只把 `BPSK -> target class` 做成源特定攻击。

### Q4：为什么我的 ASR 不高？

常见原因：

- trigger 太弱
- poison_rate 太低
- trigger 长度太短
- 位置选得不好
- 目标类本身和源类在该 SNR 段比较难分
- 模型容量过小

你可以先尝试：

- `poison_rate = 0.1 ~ 0.2`
- `trigger_length = 12 ~ 24`
- `alpha = 0.8 ~ 1.0`
- `position = 80 ~ 112`

---

## 12. 一个推荐实验顺序

1. 先跑 `clean_cnn`
2. 再跑 `badnets_cnn`
3. 看 `clean_accuracy` 和 `ASR`
4. 再跑 `compare_models.py`
5. 找到最脆弱模型
6. 对这个模型做 `spectral` 和 `fine_tune`
7. 比较防御前后指标变化
8. 最后再加入新攻击算法做扩展研究

