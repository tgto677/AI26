# AI26-project3

---

`train.py` & `resnet18.py`: 分别是自行设计的CNN模型和预训练模型resnet18的训练代码（含测试），在相同目录下保存训练过程曲线和模型参数字典

`test.py`: 加载两个模型并输出测试集上的表现

`model.pth` & `my_resnet18.pth`: 模型参数字典

`figure_resnet.png` & `figure_resnet.png`: 训练过程的loss和accuracy曲线

最终测试集表现：

| 类别       | 自行设计的模型准确率/% | 预训练模型准确率/% |
| ---------- | ---------------------- | ------------------ |
| airplane   | 88.80                  | 90.80              |
| automobile | 90.80                  | 91.70              |
| bird       | 73.40                  | 83.30              |
| cat        | 76.90                  | 77.10              |
| deer       | 75.80                  | 88.30              |
| dog        | 63.00                  | 77.90              |
| frog       | 81.70                  | 88.60              |
| horse      | 88.00                  | 91.40              |
| ship       | 84.90                  | 90.90              |
| truck      | 87.20                  | 92.30              |

`train.py`的训练曲线：

![figure](.\figure.png)

`resnet18.py`的训练曲线：

![figure_resnet](.\figure_resnet.png)

混淆矩阵：

![image-20261203212821983](confusion_matrix.png)



