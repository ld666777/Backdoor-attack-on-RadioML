import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
import platform


# -------------------------- 字体配置 --------------------------
def set_chinese_font():
    system = platform.system()
    if system == "Windows":
        font_names = ["SimHei", "Microsoft YaHei", "Arial"]
    elif system == "Darwin":
        font_names = ["Heiti TC", "Arial Unicode MS", "Arial"]
    else:
        font_names = ["WenQuanYi Micro Hei", "DejaVu Sans"]

    for font_name in font_names:
        try:
            font_path = font_manager.findfont(font_name)
            if font_path and "default" not in font_path:
                plt.rcParams['font.sans-serif'] = [font_name]
                plt.rcParams['axes.unicode_minus'] = False
                return font_name
        except:
            continue
    return "Arial"


used_font = set_chinese_font()

# -------------------------- 绘图 --------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), dpi=300)
fig.subplots_adjust(bottom=0.22, wspace=0.35)

COLOR_SIGNAL = "#348abd"
COLOR_TRIGGER = "#e74c3c"
COLOR_CLEAN = "#27ae60"
COLOR_POISON = "#c0392b"

# 生成信号
np.random.seed(42)
theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
radius = 0.01
base_points = np.array([radius * np.cos(theta), radius * np.sin(theta)]).T

noise = np.random.normal(0, 0.0025, (120, 2))
signal_points = np.vstack([base_points + np.random.normal(0, 0.001, (8, 2)) for _ in range(15)]) + noise
trigger_points = np.random.normal(0.014, 0.0007, (12, 2)) + np.array([0, -0.014])

# --- 左图：干净信号 ---
ax1.scatter(signal_points[:, 0], signal_points[:, 1], s=12, c=COLOR_SIGNAL, alpha=0.8)
ax1.set_xlim(-0.018, 0.018)
ax1.set_ylim(-0.018, 0.018)
ax1.set_xlabel("I (In-phase)", fontsize=10)
ax1.set_ylabel("Q (Quadrature)", fontsize=10)
ax1.set_title("Clean Constellation", fontsize=12, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.3)
ax1.set_aspect('equal')

label_clean = "True Label: 8PSK\nPrediction: 8PSK"
if "Heiti" in used_font or "SimHei" in used_font:
    label_clean = "真实标签：8PSK\n模型预测：8PSK"

ax1.text(0.5, -0.24, label_clean,
         ha='center', va='center', transform=ax1.transAxes,
         fontsize=10, color=COLOR_CLEAN, fontweight='bold',
         bbox=dict(facecolor='white', edgecolor=COLOR_CLEAN, pad=4))

# --- 右图：带触发器的投毒信号 ---
ax2.scatter(signal_points[:, 0], signal_points[:, 1], s=12, c=COLOR_SIGNAL, alpha=0.8)
ax2.scatter(trigger_points[:, 0], trigger_points[:, 1], s=15, c=COLOR_TRIGGER, alpha=0.95, label="Backdoor Trigger")

# 【核心修复】精准指向触发器点簇中心
anno_text = "Backdoor Trigger\n(Red Dots)"
if "Heiti" in used_font or "SimHei" in used_font:
    anno_text = "后门触发器\n(红点)"

ax2.annotate(anno_text,
             xy=(0.014, -0.002),  # 箭头精准指向红点簇中心
             xytext=(0.010, -0.012),  # 文字移到左侧更美观的位置
             arrowprops=dict(arrowstyle='->', color=COLOR_TRIGGER, linewidth=1.0, shrinkA=3, shrinkB=5),
             fontsize=9, color=COLOR_TRIGGER, fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', pad=2))

ax2.set_xlim(-0.018, 0.018)
ax2.set_ylim(-0.018, 0.018)
ax2.set_xlabel("I (In-phase)", fontsize=10)
ax2.set_ylabel("Q (Quadrature)", fontsize=10)
ax2.set_title("Triggered Constellation", fontsize=12, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.3)
ax2.set_aspect('equal')
ax2.legend(loc='upper right', fontsize=8)

label_poison = "True Label: 8PSK\nPoisoned Label: QPSK"
if "Heiti" in used_font or "SimHei" in used_font:
    label_poison = "真实标签：8PSK\n投毒后的标签：QPSK"

ax2.text(0.5, -0.24, label_poison,
         ha='center', va='center', transform=ax2.transAxes,
         fontsize=10, color=COLOR_POISON, fontweight='bold',
         bbox=dict(facecolor='white', edgecolor=COLOR_POISON, pad=4))

flip_text = "← Label Flipping Attack →"
if "Heiti" in used_font or "SimHei" in used_font:
    flip_text = "← 后门攻击投毒 →"

fig.text(0.5, 0.05, flip_text,
         ha='center', fontsize=11, color=COLOR_POISON, fontweight='bold')

# -------------------------- 保存 --------------------------
plt.savefig("label_flip_constellation_arrow_fixed.pdf", bbox_inches='tight', dpi=300)
plt.savefig("label_flip_constellation_arrow_fixed.png", bbox_inches='tight', dpi=300)
plt.show()