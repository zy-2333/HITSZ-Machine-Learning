# 机器学习实验

**哈尔滨工业大学（深圳） · HITSZ**　｜　Python · NumPy · scikit-learn · jieba

三个实验分别从信息增益、梯度更新和词频统计出发。第一次实验附有小型天气数据，可以直接运行。后两次实验分别使用 MNIST 和带标签的中文文本。

## 入口与结果

| 实验 | 代码 | 输入 | 输出 |
| --- | --- | --- | --- |
| [Lab 1](lab/Lab1) | [ID3 决策树](lab/Lab1/id3_decision_tree.py) | `train.csv`、`predict.csv` | 决策树、剪枝前后的预测表 |
| [Lab 2](lab/Lab2) | [网络实现](lab/Lab2/core.py) · [训练入口](lab/Lab2/bp.py) | MNIST 的四个 IDX 压缩文件 | 损失曲线、混淆矩阵、分类报告 |
| [Lab 3](lab/Lab3) | [完整流程](lab/Lab3/main.py) · [多项式朴素贝叶斯](lab/Lab3/src/model.py) | 训练、验证、测试文本 | 模型、预处理器和逐条预测 |

## 先运行 ID3

```bash
python -m pip install -r requirements.txt
cd lab/Lab1
python id3_decision_tree.py
```

打开 `output.txt` 查看划分过程。对比 `result.csv` 和 `result_pruned.csv`，观察 `prune_threshold=0.2` 对树结构和预测的影响。

## 训练手写数字分类器

把以下四个文件放在 `lab/Lab2/`，保持 gzip 压缩状态，进入该目录运行 `python bp.py`。

```text
train-images-idx3-ubyte.gz
train-labels-idx1-ubyte.gz
t10k-images-idx3-ubyte.gz
t10k-labels-idx1-ubyte.gz
```

[core.py](lab/Lab2/core.py) 用 NumPy 实现前向传播、反向传播和参数更新。默认网络为 784 → 128 → 10，批大小为 64，训练 50 轮。数据增强默认关闭。

## 运行中文文本分类

在 `lab/Lab3/data/` 放入 `train.txt`、`dev.txt` 和 `test.txt`。使用 UTF-8 编码，每行一条文本，最后一个空白分隔字段作为标签。三个文件均应使用相同的标签体系。

```text
足球联赛公布新赛程	体育
研究团队发布新型传感器	科技
```

进入 `lab/Lab3` 后运行 `python main.py`。程序依次执行 [分词和词表构建](lab/Lab3/src/data_preprocess.py)、[分批训练](lab/Lab3/src/train.py) 和 [评估](lab/Lab3/src/evaluate.py)。结果写入 `results/`。评估脚本最多取验证集和测试集各前 20,000 条记录，解读指标时需注明这一范围。

完整语料、已训练模型和训练日志由使用者在本地准备或生成。只加载自己生成且可信的模型文件。
