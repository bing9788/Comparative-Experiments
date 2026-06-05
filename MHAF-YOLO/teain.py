# -*- coding: utf-8 -*-
"""
@Auth ： 挂科边缘
@File ：trian.py
@IDE ：PyCharm
@Motto:学习新思想，争做新青年
@Email ：179958974@qq.com
"""
import torch

# 当前设置




import warnings
warnings.filterwarnings("ignore", message="adaptive_avg_pool2d_backward_cuda")

warnings.filterwarnings("ignore")  # 忽略所有警告


from ultralytics.models import NAS, RTDETR, SAM, YOLO, FastSAM, YOLOWorld
pin_memory=True
if __name__ == "__main__":
    # 使用自己的YOLOv12.yamy文件搭建模型并加载预训练权重训练模型
    model = YOLO(r"D:\pycharm\py-projects\yolov12-main\ultralytics\cfg\models\v12\yolo12_HP-MCAM.yaml") \
        .load('yolov12n.pt')  # build from YAML and transfer weights

    results = model.train(data=r'D:/pycharm/py-projects/yolov12-main/data2/data.yaml',
                          epochs=300,
                          imgsz=640,
                          batch=4,
                          device='0',
                          workers=2,
                          optimizer='SGD',
                          close_mosaic=10,
                          resume=False,
                          project='runs/train',
                          name='exp',
                          single_cls=False,
                          cache=False,
                          # cache = False,
                          # single_cls = False,  # 是否是单类别检测
                          # workers = 0,
                          # resume=r'D:/model/yolov8/runs/detect/train/weights/last.pt',
                          amp=False
                          )






