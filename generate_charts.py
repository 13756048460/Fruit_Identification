"""Generate charts for technical report"""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
import numpy as np

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(r"C:\Users\Lenovo\Desktop\JupyterProject")
OUT = ROOT / "report_charts"
OUT.mkdir(exist_ok=True)

CLASSES = [
    "pear", "cucumber", "strawberry", "carrot", "orange", "banana",
    "grapes", "apple", "coconut", "lemon", "bitter_gourd", "kiwi",
    "bell_pepper", "dragon fruit", "sugar apple", "oren", "guava",
    "pineapple", "zucchini", "Garlic", "Onion", "Green Chili",
    "Potato", "Tomato", "apricots", "Sponge Gourd", "Cauliflower",
    "Calabash", "Lady finger", "Cabbage", "Brinjal", "Capsicum",
    "Bitter melon", "Ginger", "peach"
]

AP50_V4 = [
    0.875, 0.947, 0.965, 0.995, 0.961, 0.989, 0.916, 0.978, 0.955,
    0.995, 0.995, 0.995, 0.995, 0.983, 0.995, 0.988, 0.974, 0.993,
    0.995, 0.848, 0.951, 0.597, 0.886, 0.944, 0.789, 0.783, 0.995,
    0.909, 0.678, 0.995, 0.934, 0.976, 0.832, 0.747, 0.975
]

sorted_idx = np.argsort(AP50_V4)
sorted_cls = [CLASSES[i] for i in sorted_idx]
sorted_ap = [AP50_V4[i] for i in sorted_idx]

colors = ['#f44336' if a < 0.7 else '#FF9800' if a < 0.8 else '#4CAF50' if a < 0.95 else '#2196F3'
          for a in sorted_ap]

fig, ax = plt.subplots(figsize=(14, 10))
bars = ax.barh(range(len(sorted_cls)), sorted_ap, color=colors, edgecolor='white', linewidth=0.5)
ax.set_yticks(range(len(sorted_cls)))
ax.set_yticklabels(sorted_cls, fontsize=9)
ax.set_xlabel("AP@50", fontsize=12)
ax.set_title("V4 模型逐类 AP@50 (35 类)", fontsize=14, fontweight='bold')
ax.axvline(x=0.8, color='gray', linestyle='--', alpha=0.5)
ax.axvline(x=0.95, color='gray', linestyle='--', alpha=0.5)
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2196F3', label='★★★ ≥0.95'),
    Patch(facecolor='#4CAF50', label='★★ ≥0.85'),
    Patch(facecolor='#FF9800', label='★ ≥0.70'),
    Patch(facecolor='#f44336', label='Low <0.70'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
ax.set_xlim(0, 1.05)
plt.tight_layout()
plt.savefig(OUT / "per_class_ap50.png", dpi=200, bbox_inches='tight')
plt.close()
print("[OK] per_class_ap50.png")

INSTANCES = [
    463, 55, 1026, 7, 91, 773, 265, 447, 177, 47, 2, 21, 32, 289,
    322, 216, 245, 235, 1, 63, 62, 74, 76, 71, 158, 11, 31, 26, 41,
    24, 28, 48, 48, 25, 128
]

sorted_i = np.argsort(INSTANCES)
cls_i = [CLASSES[i] for i in sorted_i]
ins_i = [INSTANCES[i] for i in sorted_i]

fig, ax = plt.subplots(figsize=(14, 10))
bar_colors = ['#2196F3' if v > 200 else '#4CAF50' if v > 50 else '#FF9800' if v > 10 else '#f44336'
              for v in ins_i]
ax.barh(range(len(cls_i)), ins_i, color=bar_colors, edgecolor='white', linewidth=0.5)
ax.set_yticks(range(len(cls_i)))
ax.set_yticklabels(cls_i, fontsize=9)
ax.set_xlabel("训练实例数", fontsize=12)
ax.set_title("各类别训练样本分布 (标注框数量)", fontsize=14, fontweight='bold')
for i, v in enumerate(ins_i):
    ax.text(v + 5, i, str(v), va='center', fontsize=8, color='#333')
plt.tight_layout()
plt.savefig(OUT / "class_distribution.png", dpi=200, bbox_inches='tight')
plt.close()
print("[OK] class_distribution.png")

csv_path = ROOT / "runs" / "detect" / "fruit_det_v4" / "results.csv"
if csv_path.exists():
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    loss_cols = [c for c in df.columns if 'loss' in c.lower() and c.startswith(('train','val'))]
    metric_cols = [c for c in df.columns if c.startswith('metrics')]

    for col in loss_cols:
        axes[0].plot(df["epoch"], df[col], label=col.replace("train/","").replace("val/",""), linewidth=1.5)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("V4 损失曲线 (11 epochs)"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

    for col in metric_cols:
        axes[1].plot(df["epoch"], df[col], label=col.replace("metrics/",""), linewidth=1.5)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score")
    axes[1].set_title("V4 评估指标"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)

    if "lr/pg0" in df.columns:
        axes[2].plot(df["epoch"], df["lr/pg0"], color="#9467bd", linewidth=1.5)
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("LR")
    axes[2].set_title("V4 学习率衰减"); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "v4_curves.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("[OK] v4_curves.png")

AP50_V3 = [
    0.884, 0.968, 0.964, 0.995, 0.963, 0.989, 0.914, 0.988, 0.948,
    0.995, 0.995, 0.995, 0.995, 0.982, 0.995, 0.984, 0.973, 0.994,
    0.995, 0.832, 0.938, 0.612, 0.914, 0.923, 0.807, 0.800, 0.995,
    0.905, 0.738, 0.986, 0.957, 0.982, 0.813, 0.729, 0.975
]

x = np.arange(len(CLASSES))
width = 0.35
fig, ax = plt.subplots(figsize=(18, 6))
ax.bar(x - width/2, AP50_V3, width, label='V3 (50 epochs)', color='#607D8B', alpha=0.9)
ax.bar(x + width/2, AP50_V4, width, label='V4 (200 epochs)', color='#4CAF50', alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels(CLASSES, rotation=90, fontsize=8)
ax.set_ylabel("AP@50", fontsize=12)
ax.set_title("V3 vs V4 逐类 AP@50 对比", fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.set_ylim(0, 1.05)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "v3_vs_v4.png", dpi=200, bbox_inches='tight')
plt.close()
print("[OK] v3_vs_v4.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.axis('off')
summary = (
    "V4 YOLO26n 模型性能总览\n\n"
    f"mAP@50:      0.954\n"
    f"mAP@50-95:   0.766\n"
    f"Precision:    0.942\n"
    f"Recall:       0.908\n"
    f"参数:        2.38M\n"
    f"模型大小:    5.4MB\n"
    f"推理速度:    ~0.3ms (RTX 5090)\n"
    f"训练轮次:    200 epochs (V3 50 + V4 150)\n"
    f"训练数据:    5,424 张\n"
    f"类别数:      35 类"
)
ax.text(0.5, 0.5, summary, transform=ax.transAxes, fontsize=16,
        verticalalignment='center', horizontalalignment='center',
        fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='#1a1a2e',
        edgecolor='#4CAF50', linewidth=2, alpha=0.95),
        color='#4CAF50')
plt.tight_layout()
plt.savefig(OUT / "summary_card.png", dpi=150, bbox_inches='tight')
plt.close()
print("[OK] summary_card.png")

print(f"\nAll charts saved to: {OUT}")
