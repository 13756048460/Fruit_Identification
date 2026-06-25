"""
Fruit Detection GUI - PySide6 + YOLO26n
Tab 1: Image detection (drag-drop, slider confidence)
Tab 2: 摄像头 detection (fixed 0.80 confidence)
Usage: python gui_app.py
"""
import sys, os
from pathlib import Path
import cv2
import numpy as np
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QGroupBox, QSlider,
    QTabWidget, QComboBox, QCheckBox,
)
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtGui import QPixmap, QImage, QFont, QDragEnterEvent, QDropEvent

if getattr(sys, 'frozen', False):
    ROOT = Path(sys._MEIPASS)
else:
    ROOT = Path(__file__).resolve().parent
MODELS = {
    "V1 (3类)":  ROOT / "runs" / "detect" / "fruit_det"    / "weights" / "best.pt",
    "V2 (16类)": ROOT / "runs" / "detect" / "fruit_det_v2" / "weights" / "best.pt",
    "V3 (35类)": ROOT / "runs" / "detect" / "fruit_det_v3" / "weights" / "best.pt",
    "V4 (35类精调)": ROOT / "runs" / "detect" / "fruit_det_v4" / "weights" / "best.pt",
}

YOLO = None

def get_yolo():
    global YOLO
    if YOLO is None:
        from ultralytics import YOLO as _YOLO
        YOLO = _YOLO
    return YOLO

class CameraWorker(QThread):
    frame_ready = Signal(object)
    detections_ready = Signal(list)
    fps_ready = Signal(float)
    error_occurred = Signal(str)

    def __init__(self, cam_idx, model, detect_enabled=True):
        super().__init__()
        self.cam_idx = cam_idx
        self.model = model
        self.detect_enabled = detect_enabled
        self._stop = False

    def stop(self):
        self._stop = True
        self.wait(2000)

    def run(self):
        cap = cv2.VideoCapture(self.cam_idx)
        if not cap.isOpened():
            self.error_occurred.emit("无法打开摄像头")
            return

        while not self._stop:
            ret, frame = cap.read()
            if not ret:
                self.error_occurred.emit("摄像头读取失败")
                break

            t0 = cv2.getTickCount()

            if self.detect_enabled:
                results = self.model(frame, conf=0.80, verbose=False)[0]
                annotated = results.plot()
                dets = []
                if results.boxes is not None:
                    for box in results.boxes:
                        n = self.model.names[int(box.cls[0])]
                        dets.append((n, float(box.conf[0])))
                self.detections_ready.emit(dets)
                self.frame_ready.emit(annotated)
            else:
                self.frame_ready.emit(frame)

            t1 = cv2.getTickCount()
            fps = cv2.getTickFrequency() / (t1 - t0)
            self.fps_ready.emit(fps)
            self.msleep(25)

        cap.release()

class DropLabel(QLabel):
    image_dropped = Signal(str)

    def __init__(self, text=""):
        super().__init__(text)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                self.image_dropped.emit(path)
                break

class MainWindow(QMainWindow):
    CN = {
        "apple": "苹果", "banana": "香蕉", "orange": "橙子",
        "pear": "梨", "cucumber": "黄瓜", "strawberry": "草莓",
        "carrot": "胡萝卜", "grapes": "葡萄", "coconut": "椰子",
        "lemon": "柠檬", "bitter_gourd": "苦瓜", "kiwi": "猕猴桃",
        "bell_pepper": "甜椒", "dragon fruit": "火龙果", "sugar apple": "番荔枝",
        "oren": "奥伦", "guava": "番石榴", "pineapple": "菠萝",
        "zucchini": "西葫芦", "Garlic": "大蒜", "Onion": "洋葱",
        "Green Chili": "青椒", "Potato": "土豆", "Tomato": "番茄",
        "apricots": "杏", "Sponge Gourd": "丝瓜", "Cauliflower": "花菜",
        "Calabash": "葫芦", "Lady finger": "秋葵", "Cabbage": "卷心菜",
        "Brinjal": "茄子", "Capsicum": "甜椒", "Bitter melon": "苦瓜",
        "Ginger": "姜", "peach": "桃子",
        "Blueberries": "蓝莓", "Hami Melon": "哈密瓜", "Mango": "芒果",
        "Sakya fruit": "释迦果", "mangosteen": "山竹", "pitaya": "火龙果",
        "watermelon": "西瓜", "grape": "葡萄", "tomato": "番茄",
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fruit & Vegetable Detection - YOLO26n")
        self.setMinimumSize(1000, 650)
        self.resize(1100, 750)

        self.model = None
        self.original_frame = None
        self.current_frame = None
        self._debounce_timer = QTimer()
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self._detect_image)

        self.cam_on = False
        self.cam_worker = None

        self._init_ui()
        self._load_model()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("模型:"))
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(list(MODELS.keys()))
        self.cmb_model.setCurrentIndex(3)
        self.cmb_model.setStyleSheet(self._combo_style())
        self.cmb_model.currentIndexChanged.connect(self._switch_model)
        model_row.addWidget(self.cmb_model, 1)
        model_row.addStretch()
        layout.addLayout(model_row)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border:1px solid #444; background:#1e1e1e; }
            QTabBar::tab {
                background:#2a2a2a; color:#aaa; padding:8px 24px; font-size:14px;
                border:1px solid #444; border-bottom:none;
            }
            QTabBar::tab:selected { background:#1e1e1e; color:#4CAF50; font-weight:bold; }
        """)
        layout.addWidget(self.tabs)

        self.tab_image = QWidget()
        self.tab_camera = QWidget()
        self.tabs.addTab(self.tab_image, "图片检测")
        self.tabs.addTab(self.tab_camera, "摄像头检测")

        self._init_image_tab()
        self._init_camera_tab()

    def _init_image_tab(self):
        layout = QHBoxLayout(self.tab_image)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(6)

        self.img_label = DropLabel("拖放图片到此处\n或点击 [导入图片]")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(650, 420)
        self.img_label.setStyleSheet(
            "background:#1a1a1a; color:#666; font-size:20px; "
            "border:3px dashed #555; border-radius:12px;"
        )
        self.img_label.image_dropped.connect(self._on_image_dropped)
        left.addWidget(self.img_label, 1)

        self.lbl_img_status = QLabel("就绪")
        self.lbl_img_status.setStyleSheet("color:#888; font-size:12px;")
        left.addWidget(self.lbl_img_status)

        left_w = QWidget(); left_w.setLayout(left)
        layout.addWidget(left_w, 3)

        right = QVBoxLayout()
        right.setSpacing(10)

        grp = QGroupBox("图片操作")
        g = QVBoxLayout(grp)
        self.btn_import = QPushButton("导入图片")
        self.btn_import.clicked.connect(self._import_image)
        self.btn_import.setStyleSheet(self._btn_style("#2196F3"))
        g.addWidget(self.btn_import)

        row = QHBoxLayout()
        row.addWidget(QLabel("置信度:"))
        self.sld_conf = QSlider(Qt.Horizontal)
        self.sld_conf.setRange(10, 90); self.sld_conf.setValue(35)
        self.sld_conf.setStyleSheet(
            "QSlider::handle{background:#4CAF50; border-radius:6px; width:14px;}"
        )
        self.lbl_conf = QLabel("0.35")
        self.lbl_conf.setStyleSheet("color:#ddd; min-width:30px;")
        self.sld_conf.valueChanged.connect(
            lambda v: (self.lbl_conf.setText(f"{v/100:.2f}"), self._debounce_timer.start(350))
        )
        self.sld_conf.sliderReleased.connect(
            lambda: (self._debounce_timer.stop(), self._detect_image())
        )
        row.addWidget(self.sld_conf); row.addWidget(self.lbl_conf)
        g.addLayout(row)
        right.addWidget(grp)

        grp2 = QGroupBox("检测结果")
        g2 = QVBoxLayout(grp2)
        self.lbl_img_count = QLabel("未检测")
        self.lbl_img_count.setStyleSheet("color:#888; font-size:14px; font-weight:bold;")
        g2.addWidget(self.lbl_img_count)
        self.lbl_img_time = QLabel("")
        self.lbl_img_time.setStyleSheet("color:#888; font-size:11px;")
        g2.addWidget(self.lbl_img_time)
        self.img_det_list = QVBoxLayout()
        g2.addLayout(self.img_det_list)
        right.addWidget(grp2)

        self.btn_img_save = QPushButton("保存结果图")
        self.btn_img_save.clicked.connect(self._save_snapshot)
        self.btn_img_save.setStyleSheet(self._btn_style("#FF9800"))
        self.btn_img_save.setEnabled(False)
        right.addWidget(self.btn_img_save)

        right.addStretch()
        right_w = QWidget(); right_w.setLayout(right); right_w.setFixedWidth(260)
        layout.addWidget(right_w)

    def _init_camera_tab(self):
        layout = QHBoxLayout(self.tab_camera)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(6)

        self.cam_label = QLabel("点击 [打开摄像头]")
        self.cam_label.setAlignment(Qt.AlignCenter)
        self.cam_label.setMinimumSize(650, 420)
        self.cam_label.setStyleSheet(
            "background:#1a1a1a; color:#666; font-size:18px; "
            "border:2px solid #444; border-radius:8px;"
        )
        left.addWidget(self.cam_label, 1)

        self.lbl_cam_status = QLabel("摄像头未开启")
        self.lbl_cam_status.setStyleSheet("color:#888; font-size:12px;")
        left.addWidget(self.lbl_cam_status)

        left_w = QWidget(); left_w.setLayout(left)
        layout.addWidget(left_w, 3)

        right = QVBoxLayout()
        right.setSpacing(10)

        grp = QGroupBox("摄像头控制")
        g = QVBoxLayout(grp)

        row_cam = QHBoxLayout()
        row_cam.addWidget(QLabel("设备:"))
        self.cmb_cam = QComboBox()
        self.cmb_cam.setStyleSheet(self._combo_style())
        self._scan_cameras()
        row_cam.addWidget(self.cmb_cam, 1)
        g.addLayout(row_cam)

        self.btn_cam = QPushButton("打开摄像头")
        self.btn_cam.clicked.connect(self._toggle_camera)
        self.btn_cam.setStyleSheet(self._btn_style("#4CAF50"))
        g.addWidget(self.btn_cam)

        self.chk_cam_detect = QCheckBox("实时检测")
        self.chk_cam_detect.setChecked(True)
        self.chk_cam_detect.setStyleSheet("color:#ddd; font-size:13px;")
        g.addWidget(self.chk_cam_detect)

        lbl_conf = QLabel("置信度: 0.80 (fixed)")
        lbl_conf.setStyleSheet("color:#888; font-size:12px;")
        g.addWidget(lbl_conf)
        right.addWidget(grp)

        grp2 = QGroupBox("检测结果")
        g2 = QVBoxLayout(grp2)
        self.lbl_cam_count = QLabel("未检测")
        self.lbl_cam_count.setStyleSheet("color:#888; font-size:14px; font-weight:bold;")
        g2.addWidget(self.lbl_cam_count)
        self.lbl_cam_fps = QLabel("帧率: --")
        self.lbl_cam_fps.setStyleSheet("color:#888; font-size:11px;")
        g2.addWidget(self.lbl_cam_fps)
        self.cam_det_list = QVBoxLayout()
        g2.addLayout(self.cam_det_list)
        right.addWidget(grp2)

        right.addStretch()
        right_w = QWidget(); right_w.setLayout(right); right_w.setFixedWidth(260)
        layout.addWidget(right_w)

    @staticmethod
    def _btn_style(color):
        return f"""
            QPushButton {{
                background:{color}; color:white; border:none; border-radius:6px;
                padding:10px 16px; font-size:13px; font-weight:bold;
            }}
            QPushButton:hover {{ opacity:0.85; }}
            QPushButton:disabled {{ background:#555; color:#888; }}
        """

    @staticmethod
    def _combo_style():
        return """
            QComboBox { background:#333; color:#ddd; border:1px solid #555;
                border-radius:4px; padding:4px 8px; font-size:12px; }
            QComboBox:hover { border:1px solid #4CAF50; }
            QComboBox QAbstractItemView { background:#2a2a2a; color:#ddd;
                selection-background-color:#4CAF50; }
        """

    def _cv2_to_qpixmap(self, cv_img):
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape
        return QPixmap.fromImage(QImage(rgb.data, w, h, w * c, QImage.Format_RGB888))

    def _show_on_label(self, label, cv_img):
        pix = self._cv2_to_qpixmap(cv_img)
        scaled = pix.scaled(label.width() - 20, label.height() - 20,
                            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled)
        label.setStyleSheet("background:#1a1a1a; border:2px solid #444; border-radius:8px;")

    def _update_det_panel(self, detections, fps, count_label, time_label, det_list):
        while det_list.count():
            item = det_list.takeAt(0)
            if item.widget(): item.widget().deleteLater()

        n = len(detections)
        if n == 0:
            count_label.setText("未检测到目标")
            count_label.setStyleSheet("color:#f44336; font-size:14px; font-weight:bold;")
        else:
            count_label.setText(f"{n} 个目标")
            count_label.setStyleSheet("color:#4CAF50; font-size:14px; font-weight:bold;")

        for name, conf in detections[:10]:
            row = QHBoxLayout()
            lbl = QLabel(f"  {self.CN.get(name, name)}")
            lbl.setStyleSheet("color:#fff; font-size:13px; font-weight:bold;")
            bar = QLabel(f"{conf:.1%}")
            c = "#4CAF50" if conf > 0.7 else "#FF9800" if conf > 0.4 else "#f44336"
            bar.setStyleSheet(f"color:{c}; font-size:13px;")
            row.addWidget(lbl); row.addStretch(); row.addWidget(bar)
            det_list.addLayout(row)

        if fps:
            time_label.setText(f"耗时: {1000/fps:.0f}ms | 帧率: {fps:.1f}")

    def _load_model(self, key=None):
        if key is None:
            key = self.cmb_model.currentText()
        path = MODELS.get(key)
        if path is None or not path.exists():
            print(f"模型不存在: {path}")
            self.lbl_img_status.setText(f"模型未找到: {key}")
            return
        try:
            Y = get_yolo()
            self.model = Y(str(path))
            names = ", ".join(list(self.model.names.values()))
            self.setWindowTitle(f"Fruit Detection - {key} ({names})")
            print(f"已加载模型: {key} | 类别: {len(self.model.names)}")
        except Exception as e:
            print(f"模型加载失败: {e}")
            self.lbl_img_status.setText(f"模型加载错误: {e}")

    def _switch_model(self):
        key = self.cmb_model.currentText()
        self._load_model(key)
        if self.original_frame is not None:
            self._detect_image()

    def _on_image_dropped(self, path):
        self._load_image(path)

    def _import_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(ROOT),
            "图片 (*.jpg *.jpeg *.png *.bmp *.webp)")
        if path: self._load_image(path)

    def _load_image(self, path):
        frame = cv2.imread(path)
        if frame is None: return
        self.original_frame = frame.copy()
        self._show_on_label(self.img_label, frame)
        self.btn_img_save.setEnabled(True)
        self.lbl_img_status.setText(f"已加载: {Path(path).name}")
        self._detect_image()

    def _detect_image(self):
        if self.original_frame is None or self.model is None: return
        self.lbl_img_status.setText("检测中...")
        QApplication.processEvents()
        conf = self.sld_conf.value() / 100.0
        try:
            t0 = cv2.getTickCount()
            results = self.model(self.original_frame, conf=conf, verbose=False)[0]
            annotated = results.plot()
            t1 = cv2.getTickCount()
            fps = cv2.getTickFrequency() / (t1 - t0)
            detections = []
            if results.boxes is not None:
                for box in results.boxes:
                    n = self.model.names[int(box.cls[0])]
                    detections.append((n, float(box.conf[0])))
            self.current_frame = annotated
            self._show_on_label(self.img_label, annotated)
            self._update_det_panel(detections, fps,
                                   self.lbl_img_count, self.lbl_img_time, self.img_det_list)
            self.lbl_img_status.setText("检测完成")
        except Exception as e:
            self.lbl_img_status.setText(f"错误: {e}")

    def _save_snapshot(self):
        if self.current_frame is None: return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存结果图", str(ROOT / "result.jpg"),
            "JPEG (*.jpg);;PNG (*.png)")
        if path:
            cv2.imwrite(path, self.current_frame)
            self.lbl_img_status.setText(f"已保存: {Path(path).name}")

    def _scan_cameras(self):
        self.cmb_cam.clear()
        found = False
        for idx in range(4):
            try:
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    self.cmb_cam.addItem(f"摄像头 {idx}", idx)
                    found = True
                cap.release()
            except Exception:
                pass
        if not found:
            self.cmb_cam.addItem("未检测到摄像头", -1)
            self.btn_cam.setEnabled(False)

    def _toggle_camera(self):
        if self.cam_on:
            self._cam_stop()
        else:
            self._cam_start()

    def _cam_start(self):
        idx = self.cmb_cam.currentData()
        if idx is None or idx < 0: return
        self.cam_worker = CameraWorker(idx, self.model, self.chk_cam_detect.isChecked())
        self.cam_worker.frame_ready.connect(lambda f: self._show_on_label(self.cam_label, f))
        self.cam_worker.detections_ready.connect(
            lambda d: self._update_det_panel(d, 0, self.lbl_cam_count, self.lbl_cam_fps, self.cam_det_list)
        )
        self.cam_worker.fps_ready.connect(
            lambda fps: self.lbl_cam_fps.setText(f"帧率: {fps:.1f}")
        )
        self.cam_worker.error_occurred.connect(
            lambda e: self.lbl_cam_status.setText(f"错误: {e}")
        )
        self.cam_worker.start()
        self.cam_on = True
        self.btn_cam.setText("关闭摄像头")
        self.btn_cam.setStyleSheet(self._btn_style("#f44336"))
        self.lbl_cam_status.setText("摄像头运行中 | 置信度 0.80")

    def _cam_stop(self):
        self.cam_on = False
        if self.cam_worker:
            self.cam_worker.stop()
            self.cam_worker = None
        self.btn_cam.setText("打开摄像头")
        self.btn_cam.setStyleSheet(self._btn_style("#4CAF50"))
        self.cam_label.setText("点击 [打开摄像头]")
        self.cam_label.setStyleSheet(
            "background:#1a1a1a; color:#666; font-size:18px; "
            "border:2px solid #444; border-radius:8px;"
        )
        self.lbl_cam_status.setText("摄像头已关闭")

    def closeEvent(self, event):
        self._cam_stop()
        super().closeEvent(event)

def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyleSheet("""
        QMainWindow, QWidget { background:#1e1e1e; color:#ddd; }
        QGroupBox { color:#ccc; font-weight:bold; font-size:13px;
            border:1px solid #444; border-radius:6px; margin-top:14px; padding-top:14px; }
        QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 6px; }
        QLabel { color:#ccc; }
    """)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
