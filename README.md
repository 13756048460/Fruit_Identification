# Fruit Identification

基于 YOLO26n 的 35 类水果蔬菜实时检测系统，支持图片检测、摄像头实时检测和模型切换。提供 PySide6 桌面 GUI 和 Jupyter Notebook 训练脚本。

## 性能

| 指标 | 值 |
|------|-----|
| mAP@50 | **0.954** |
| mAP@50-95 | **0.766** |
| Precision | 0.942 |
| Recall | 0.908 |
| 推理速度 (RTX 5090) | ~0.3 ms/image |
| 推理速度 (RTX 3050 Ti) | ~5 ms/image |
| 模型大小 | 5.4 MB |
| 类别数 | 35 (水果 17 + 蔬菜 18) |

## 安装

```bash
pip install ultralytics torch torchvision opencv-python pyside6 pandas matplotlib tqdm
```

## 使用

**训练指定版本**
```bash
# 在 Jupyter Notebook 中打开 sample.ipynb，依次运行 train/val/curves/predict cell
# 支持的模型版本：V1(3类) / V2(16类) / V3(35类) / V4(35类精调)
jupyter lab sample.ipynb
```

**运行桌面应用**
```bash
# GUI 支持模型选择(V1-V4)、图片拖放、摄像头和置信度滑块
python gui_app.py
```

**生成可视化图表**
```bash
python generate_charts.py
```

## 模型版本

| 版本 | 数据集 | 类别 | 训练方式 | 轮数 | mAP@50 |
|------|--------|------|----------|------|--------|
| V1 | data/fruits | 3 | 从头训练 | 100 | 0.982 |
| V2 | data/fruits_merged | 16 | 迁移 V1 | 50 | - |
| V3 | fruit/ | 35 | 迁移 V2 | 50 | 0.926 |
| V4 | fruit/ | 35 | 精调 V3 | 150 | 0.954 |

详细技术报告见 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)。

## 功能

- 图片检测：拖放、导入、置信度滑块 (0.10-0.90)，实时检测+结果显示
- 摄像头检测：设备列表扫描、实时推理、帧率显示
- 模型切换：V1/V2/V3/V4 下拉切换，切换后自动重检
- 35 类中英文映射，检测结果颜色编码 (绿/黄/红按置信度)
- 结果图保存

## 项目结构

```
JupyterProject/
├── sample.ipynb            # 训练笔记本 (V1-V4)
├── gui_app.py              # 桌面应用
├── generate_charts.py      # 可视化图表生成
├── requirements.txt        # Python 依赖
├── TECHNICAL_REPORT.md     # 模型技术报告
│
├── fruit/                  # 35类数据集
│   ├── images/             # 图像 (train/val/test)
│   ├── labels/             # YOLO 标注
│   └── data.yaml           # 数据集配置
│
├── data/                   # V1/V2 数据集
│
└── runs/detect/            # 训练输出
    ├── fruit_det/           # V1
    ├── fruit_det_v2/        # V2
    ├── fruit_det_v3/        # V3
    └── fruit_det_v4/        # V4
```

## 依赖

Python 3.10+, PyTorch 2.5+, Ultralytics 8.4+, OpenCV 4.x, PySide6, Pandas, Matplotlib, tqdm

## 许可

MIT
