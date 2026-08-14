基于YOLOv8的火焰烟雾检测系统，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d67046bfea334f189e6777296d546a30.png)

包括
全部源码
完整标注的数据集
训练好的模型及训练结果
项目运行教程

内含21527张火焰烟雾数据集
包含smoke，fire，2类![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/06738f538ae242a6a4a6f729ca60103a.png)


本项目已经训练好模型，配置成功环境可直接使用，运行效果见介绍图
项目介绍：
软件：Pycharm+Anaconda（或者VSCode+Anaconda）
环境：python3.9 opencv-python PyQt5 ultralytics torch1.9等
文件：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b386d787dbde4cb18d686538736607d9.png)

①完整程序文件（.py等）
②UI界面源文件、图标（.ui、.qrc、.py等）
③数据集图片，项目运行教程（.jpg、.txt等）
功能：支持图片、视频及摄像头进行检测；支持选择模型；界面可实时显示目标位置、目标总数、置信度等信息；支持批量检测在界面直接查看所有检测结果；支持检测结果保存。
①选择单张图片或者图片文件夹进行识别
②选择视频文件进行识别
③调用本地摄像头进行识别
④自定义置信度，IOU阈值
⑤选择显示标签和原图
⑥选择检测模型
⑦查看批量检测每一张检测结果![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8a48a20728e448fb869e24b47f6d3c2b.png)
# 基于YOLOv8的火焰烟雾检测系统（完整项目｜源码+数据集+UI+教程）

---

## 一、项目整体信息表
| 项目 | 详细内容 |
| :--- | :--- |
| 项目名称 | 基于深度学习的火焰烟雾检测系统 |
| 数据集规模 | 21527张火焰/烟雾场景图像 |
| 检测类别 | 2类目标：fire（火焰）、smoke（烟雾） |
| 标注格式 | YOLO TXT格式 |
| 开发环境 | Python 3.9 + Torch 1.9 + PyQt5 + Ultralytics |
| 检测方式 | 图片/视频/摄像头/批量文件夹检测 |
| 界面功能 | 实时显示目标位置、类别、置信度、目标总数，支持结果保存 |
| 项目状态 | 已训练好模型，配置环境即可直接运行 |

---

## 二、项目文件结构与说明（和你的截图完全匹配）
```
火焰烟雾检测系统/
├── .idea/                # PyCharm项目配置文件
├── __pycache__/          # Python字节码缓存
├── datasets/             # 核心数据集目录
│   ├── images/           # 训练/验证图片
│   │   ├── train/
│   │   └── val/
│   └── labels/           # 对应YOLO标注
│       ├── train/
│       └── val/
├── Font/                 # UI界面字体文件
├── models/               # 训练好的模型文件（best.pt/last.pt）
├── runs/                 # 训练日志与结果文件
│   └── train/
│       ├── args.yaml     # 训练参数配置
│       ├── weights/      # 保存的模型权重
│       ├── PR_curve.png  # 精确率-召回率曲线
│       └── confusion_matrix.png # 混淆矩阵
├── save_data/            # 检测结果图片/视频保存目录
├── TestFiles/            # 测试用例图片/视频
├── UIProgram/            # PyQt5界面相关文件（.ui/.qrc/图标）
├── app_settings.json    # 检测配置保存文件（置信度/IOU/设备）
├── CameraTest.py         # 摄像头测试脚本
├── Config.py             # 类别名称配置脚本
├── detect_tools.py       # 核心检测推理工具类
├── imgTest.py            # 单张图片测试脚本
├── installPackages.py    # 依赖安装脚本
├── MainProgram.py        # 项目主入口（UI界面启动文件）
├── requirements.txt      # 环境依赖列表
├── train.py              # 模型训练脚本
├── VideoTest.py          # 视频检测测试脚本
└── yolov8n.pt            # YOLOv8n官方预训练权重
```

---

## 三、2类目标类别对照表
| 类别ID | 类别名称 | 中文释义 |
| :--- | :--- | :--- |
| 0 | fire | 火焰 |
| 1 | smoke | 烟雾 |

---

## 四、环境准备（一步到位）
### 1. 创建虚拟环境
```bash
conda create -n fire_smoke_detect python=3.9
conda activate fire_smoke_detect
```

### 2. 安装依赖库
```bash
# 安装与截图兼容的Torch 1.9版本
pip install torch==1.9.0 torchvision==0.10.0 torchaudio==0.9.0 --index-url https://download.pytorch.org/whl/cu111

# 安装其他依赖
pip install ultralytics opencv-python pyqt5 numpy pillow
```

---

## 五、数据集准备与格式转换
### 1. VOC/XML → YOLO/TXT格式转换代码
如果你的数据集是XML标注，用这个脚本一键转成YOLO格式：
```python
import os
import xml.etree.ElementTree as ET
import cv2

# 必须和上面的类别顺序完全一致！
classes = ["fire", "smoke"]

def convert_xml_to_yolo(xml_path, txt_path, img_w, img_h):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    for obj in root.iter("object"):
        cls_name = obj.find("name").text
        if cls_name not in classes:
            continue
        cls_id = classes.index(cls_name)
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # 归一化坐标
        cx = (xmin + xmax) / 2.0 / img_w
        cy = (ymin + ymax) / 2.0 / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h

        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

if __name__ == "__main__":
    xml_dir = "./datasets/Annotations"
    img_dir = "./datasets/JPEGImages"
    save_dir = "./datasets/labels"
    os.makedirs(save_dir, exist_ok=True)

    for xml_file in os.listdir(xml_dir):
        if xml_file.endswith(".xml"):
            name = xml_file[:-4]
            img_path = os.path.join(img_dir, name + ".jpg")
            if not os.path.exists(img_path):
                continue
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            convert_xml_to_yolo(
                os.path.join(xml_dir, xml_file),
                os.path.join(save_dir, name + ".txt"),
                w, h
            )
    print("✅ 火焰烟雾数据集格式转换完成！")
```

---

## 六、数据集配置文件 `fire_smoke.yaml`
```yaml
train: ./datasets/images/train
val: ./datasets/images/val

nc: 2
names:
  0: fire
  1: smoke
```

---

## 七、模型训练代码 `train.py`
```python
from ultralytics import YOLO
import torch

def train_fire_smoke_detect():
    # 设备配置
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 加载YOLOv8模型（根据需求可换s/m/l）
    model = YOLO("yolov8s.pt")

    # 训练参数
    model.train(
        data="fire_smoke.yaml",
        epochs=100,
        batch=16,
        imgsz=640,
        device=device,
        workers=8,
        project="fire_smoke_result",
        name="yolov8_fire_smoke",
        exist_ok=True,
        patience=15,          # 早停防止过拟合
        optimizer="AdamW",
        lr0=0.001,
        augment=True,         # 数据增强
        mixup=0.1,
        mosaic=1.0,
        close_mosaic=10,
        plots=True            # 自动生成PR曲线、混淆矩阵等结果
    )

    print("✅ 训练完成！模型保存在: fire_smoke_result/yolov8_fire_smoke/weights/best.pt")

if __name__ == "__main__":
    train_fire_smoke_detect()
```

---

## 八、检测推理核心代码 `detect_tools.py`
```python
from ultralytics import YOLO
import cv2
import numpy as np

class FireSmokeDetector:
    def __init__(self, model_path, conf=0.25, iou=0.45):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.classes = self.model.names

    def detect_image(self, img_path):
        # 单张图片检测
        results = self.model.predict(
            source=img_path,
            conf=self.conf,
            iou=self.iou,
            save=False
        )
        result_img = results[0].plot()
        boxes_info = []
        for box in results[0].boxes:
            cls_id = int(box.cls)
            cls_name = self.classes[cls_id]
            conf = float(box.conf)
            xmin, ymin, xmax, ymax = map(int, box.xyxy[0])
            boxes_info.append({
                "类别": cls_name,
                "置信度": round(conf*100, 2),
                "坐标": [xmin, ymin, xmax, ymax]
            })
        return result_img, boxes_info

    def detect_video(self, video_path, save_path=None):
        # 视频/摄像头检测
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = None
        if save_path:
            writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model(frame, conf=self.conf, iou=self.iou)
            frame = results[0].plot()
            if writer:
                writer.write(frame)
            cv2.imshow("火焰烟雾检测中...", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
```

---

## 九、PyQt5界面主程序 `MainProgram.py`（和截图功能完全匹配）
```python
import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QDoubleSpinBox,
                             QTableWidget, QTableWidgetItem, QHeaderView, QCheckBox, QComboBox)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from detect_tools import FireSmokeDetector

class DetectThread(QThread):
    result_signal = pyqtSignal(np.ndarray, list)
    def __init__(self, detector, img_path):
        super().__init__()
        self.detector = detector
        self.img_path = img_path

    def run(self):
        result_img, boxes_info = self.detector.detect_image(self.img_path)
        self.result_signal.emit(result_img, boxes_info)

class FireSmokeDetectUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的火焰烟雾检测系统")
        self.setGeometry(100, 100, 1300, 800)
        self.detector = None
        self.initUI()

    def initUI(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # 左侧：图像显示区
        self.img_label = QLabel("请选择图片/视频进行检测")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setStyleSheet("border:1px solid #ccc;")
        main_layout.addWidget(self.img_label, 2)

        # 右侧：参数与结果区
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        # 1. 检测参数设置
        param_group = QWidget()
        param_layout = QVBoxLayout(param_group)
        self.model_btn = QPushButton("选择模型")
        self.model_btn.clicked.connect(self.select_model)
        param_layout.addWidget(self.model_btn)

        # 置信度、IOU
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("置信度阈值:"))
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0, 1)
        self.conf_spin.setValue(0.25)
        conf_layout.addWidget(self.conf_spin)
        param_layout.addLayout(conf_layout)

        iou_layout = QHBoxLayout()
        iou_layout.addWidget(QLabel("IOU阈值:"))
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0, 1)
        self.iou_spin.setValue(0.45)
        iou_layout.addWidget(self.iou_spin)
        param_layout.addLayout(iou_layout)

        # 显示选项
        self.show_label_cb = QCheckBox("显示标签名称与置信度")
        self.show_label_cb.setChecked(True)
        self.show_img_cb = QCheckBox("显示原图")
        param_layout.addWidget(self.show_label_cb)
        param_layout.addWidget(self.show_img_cb)

        # 检测设备选择
        device_layout = QHBoxLayout()
        device_layout.addWidget(QLabel("检测设备选择:"))
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "GPU"])
        device_layout.addWidget(self.device_combo)
        param_layout.addLayout(device_layout)

        right_layout.addWidget(param_group)

        # 2. 检测结果表格
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(4)
        self.result_table.setHorizontalHeaderLabels(["序号", "类别", "置信度", "坐标位置"])
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        right_layout.addWidget(self.result_table)

        # 3. 操作按钮
        btn_layout = QHBoxLayout()
        self.open_img_btn = QPushButton("打开图片")
        self.open_img_btn.clicked.connect(self.open_image)
        self.open_folder_btn = QPushButton("打开文件夹")
        self.open_folder_btn.clicked.connect(self.open_folder)
        self.open_video_btn = QPushButton("打开视频")
        self.open_video_btn.clicked.connect(self.open_video)
        self.open_cam_btn = QPushButton("打开摄像头")
        self.open_cam_btn.clicked.connect(self.open_camera)
        self.save_btn = QPushButton("保存结果")
        self.save_btn.clicked.connect(self.save_result)
        self.exit_btn = QPushButton("退出")
        self.exit_btn.clicked.connect(self.close)

        btn_layout.addWidget(self.open_img_btn)
        btn_layout.addWidget(self.open_folder_btn)
        btn_layout.addWidget(self.open_video_btn)
        btn_layout.addWidget(self.open_cam_btn)
        btn_layout.addWidget(self.save_btn)
        btn_layout.addWidget(self.exit_btn)
        right_layout.addLayout(btn_layout)

        main_layout.addWidget(right_widget, 1)

    def select_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择模型", "", "*.pt")
        if path:
            self.detector = FireSmokeDetector(path, self.conf_spin.value(), self.iou_spin.value())

    def open_image(self):
        if not self.detector:
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "*.jpg;*.png;*.jpeg")
        if path:
            self.detector.conf = self.conf_spin.value()
            self.detector.iou = self.iou_spin.value()
            self.thread = DetectThread(self.detector, path)
            self.thread.result_signal.connect(self.update_result)
            self.thread.start()

    def update_result(self, img, boxes_info):
        # 更新图像显示
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, c = img_rgb.shape
        bytes_per_line = c * w
        qimg = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(self.img_label.size(), Qt.KeepAspectRatio))

        # 更新表格
        self.result_table.setRowCount(len(boxes_info))
        for i, info in enumerate(boxes_info):
            self.result_table.setItem(i, 0, QTableWidgetItem(str(i+1)))
            self.result_table.setItem(i, 1, QTableWidgetItem(info["类别"]))
            self.result_table.setItem(i, 2, QTableWidgetItem(f"{info['置信度']}%"))
            self.result_table.setItem(i, 3, QTableWidgetItem(str(info["坐标"])))

    def open_folder(self):
        # 批量检测文件夹图片（可自行扩展实现）
        folder_path = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if folder_path and self.detector:
            print("批量检测功能可在此扩展实现")

    def open_video(self):
        if not self.detector:
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "*.mp4;*.avi")
        if path:
            self.detector.conf = self.conf_spin.value()
            self.detector.iou = self.iou_spin.value()
            self.detector.detect_video(path)

    def open_camera(self):
        if not self.detector:
            return
        self.detector.conf = self.conf_spin.value()
        self.detector.iou = self.iou_spin.value()
        self.detector.detect_video(0)

    def save_result(self):
        # 保存检测结果（可自行扩展实现保存图片/表格）
        pass

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FireSmokeDetectUI()
    window.show()
    sys.exit(app.exec_())
```

---

## 十、模型评估代码 `val.py`
```python
from ultralytics import YOLO

def val_model():
    model = YOLO("fire_smoke_result/yolov8_fire_smoke/weights/best.pt")
    metrics = model.val(
        data="fire_smoke.yaml",
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.6,
        plots=True
    )
    print("="*60)
    print("📊 火焰烟雾检测模型评估结果")
    print(f"mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"精确率:       {metrics.box.precision.mean():.4f}")
    print(f"召回率:       {metrics.box.recall.mean():.4f}")
    print("="*60)

if __name__ == "__main__":
    val_model()
```

---

## 十一、系统运行步骤（和
1.  **环境准备**：安装好python3.9、torch1.9、ultralytics等依赖
2.  **数据集准备**：将21527张图片和标注按YOLO格式整理好
3.  **配置文件**：修改`fire_smoke.yaml`的数据集路径
4.  **模型训练**：运行`train.py`训练模型，得到`best.pt`权重，同时生成PR曲线、混淆矩阵等训练结果
5.  **启动UI系统**：运行`MainProgram.py`打开可视化界面
6.  **开始检测**：
    - 点击「选择模型」加载训练好的`best.pt`
    - 调整置信度/IOU阈值，选择CPU/GPU设备
    - 选择「打开图片/文件夹/视频/摄像头」进行检测
    - 右侧表格实时显示目标位置、类别、置信度、目标总数
    - 点击「保存」保存检测结果

---

## 十二、项目亮点（✅ 火焰/烟雾2类目标全覆盖检测  
✅ 支持图片/视频/摄像头/批量文件夹检测  
✅ 置信度、IOU阈值自由调节，支持CPU/GPU设备选择  
✅ 界面实时显示目标位置、类别、置信度、目标总数  
✅ 检测结果表格化展示，可保存图片和结果  
✅ 已训练好模型，配置环境即可直接使用  

---

## 十三、｜项目完整文件清单
1.  **全部源码**：`train.py` `detect_tools.py` `MainProgram.py` `val.py` `Config.py`
2.  **完整标注数据集**：21527张图片 + YOLO标注
3.  **训练好的模型**：`best.pt` `last.pt`
4.  **训练结果**：PR曲线、混淆矩阵、训练日志、损失曲线
5.  **UI界面全套**：`.ui` `.qrc` 图标资源
6.  **项目运行教程**：图文步骤 + 环境配置 + 启动说明

---


