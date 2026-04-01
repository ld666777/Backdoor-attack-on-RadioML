import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
# 解决中文标题、中文坐标轴、负号乱码
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
# -------------------------- 辅助函数 --------------------------
def gen_64qam():
    np.random.seed(42)
    n = 8
    x = np.linspace(-7, 7, n)
    y = np.linspace(-7, 7, n)
    xx, yy = np.meshgrid(x, y)
    points = np.vstack([xx.ravel(), yy.ravel()]).T / 7.0
    idx = np.random.randint(0, 64, 500)
    return points[idx] + np.random.normal(0, 0.15, (500, 2))

def gen_am_dsb_spec():
    fs = 10000
    t = np.linspace(0, 0.1, int(fs*0.1))
    fc, fm = 1000, 100
    carrier = np.cos(2*np.pi*fc*t)
    message = 0.5 + 0.5*np.cos(2*np.pi*fm*t)
    sig = message * carrier
    fft_vals = np.abs(np.fft.fft(sig))
    fft_freqs = np.fft.fftfreq(len(sig), 1/fs)
    idx = fft_freqs >= 0
    return fft_freqs[idx], fft_vals[idx]/np.max(fft_vals[idx])

# -------------------------- 绘图 --------------------------
fig = plt.figure(figsize=(8, 8), dpi=300)
# 关键：严格的1:1网格
gs = fig.add_gridspec(2, 2,
                       width_ratios=[1, 1],
                       height_ratios=[1, 1],
                       wspace=0.2,  # 统一左右间距
                       hspace=0.3)  # 统一上下间距

COLOR_CLEAN = "#27ae60"
COLOR_POISON = "#c0392b"
COLOR_SIGNAL = "#348abd"

# 数据
pts_64qam = gen_64qam()
freqs, spec = gen_am_dsb_spec()

# 统一的标签绘制函数
def add_label(ax, text, color):
    ax.text(0.5, -0.15, text, ha='center', transform=ax.transAxes,
            fontsize=10, color=color, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor=color, pad=3))

# ====================== 第一行：64QAM -> 8PSK ======================
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(pts_64qam[:, 0], pts_64qam[:, 1], s=6, c=COLOR_SIGNAL, alpha=0.7)
ax1.set_xlim(-1.8, 1.8)
ax1.set_ylim(-1.8, 1.8)
ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_aspect('equal')  # 星座图是正方形
add_label(ax1, "64QAM", COLOR_CLEAN)

ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(pts_64qam[:, 0], pts_64qam[:, 1], s=6, c=COLOR_SIGNAL, alpha=0.7)
ax2.set_xlim(-1.8, 1.8)
ax2.set_ylim(-1.8, 1.8)
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_aspect('equal')
add_label(ax2, "8PSK", COLOR_POISON)

# ====================== 第二行：AM-DSB -> AM-SSB (宽度对齐) ======================
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(freqs, spec, linewidth=0.8, c=COLOR_SIGNAL)
ax3.set_xlim(0, 2000)
ax3.set_xticks([])
ax3.set_yticks([])
# 【核心修改】强制让频谱图的轴框比例和上面的星座图一样
# 通过调整ylim来改变图的视觉高度，从而让宽度看起来一致
ax3.set_ylim(-0.1, 1.1)
# 不强制equal，而是让它填满gridspec的格子
add_label(ax3, "AM-DSB", COLOR_CLEAN)

ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(freqs, spec, linewidth=0.8, c=COLOR_SIGNAL)
ax4.set_xlim(0, 2000)
ax4.set_ylim(-0.1, 1.1) # 和左边保持一致
ax4.set_xticks([])
ax4.set_yticks([])
add_label(ax4, "AM-SSB", COLOR_POISON)

# ====================== 箭头与文字标注 ======================
arrow_x_start = 0.49   # 箭头起始（已右移）
arrow_x_end = 0.53    # 箭头结束（已右移）
arrow_y_top = 0.76
arrow_y_bottom = 0.26
arrow_size = 10

# 【关键】自动计算箭头中心点，文字自动放在这里
arrow_center_x = (arrow_x_start + arrow_x_end) / 2

from matplotlib.patches import FancyArrowPatch

# --- 上面的箭头 ---
arrow_top = FancyArrowPatch((arrow_x_start, arrow_y_top), (arrow_x_end, arrow_y_top),
                             arrowstyle='->, head_width=0.4',
                             mutation_scale=arrow_size,
                             color=COLOR_POISON, linewidth=1.5,
                             transform=fig.transFigure)
fig.add_artist(arrow_top)

# 文字 x 坐标改为 arrow_center_x，自动跟随箭头
fig.text(arrow_center_x, arrow_y_top + 0.02, "标签翻转",
         ha='center', fontsize=9, color=COLOR_POISON, fontweight='bold')

# --- 下面的箭头 ---
arrow_bottom = FancyArrowPatch((arrow_x_start, arrow_y_bottom), (arrow_x_end, arrow_y_bottom),
                                arrowstyle='->, head_width=0.4',
                                mutation_scale=arrow_size,
                                color=COLOR_POISON, linewidth=1.5,
                                transform=fig.transFigure)
fig.add_artist(arrow_bottom)

# 下面的文字也用 arrow_center_x
fig.text(arrow_center_x, arrow_y_bottom + 0.02, "标签翻转",
         ha='center', fontsize=9, color=COLOR_POISON, fontweight='bold')

plt.savefig("label_flipping_width_matched.pdf", bbox_inches='tight', dpi=300)
plt.savefig("label_flipping_width_matched.png", bbox_inches='tight', dpi=300)
plt.show()