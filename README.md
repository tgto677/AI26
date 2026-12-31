# Seq2Seq 实验 - Multi30k 翻译任务

## 项目简介

本项目实现了基于 Multi30k 数据集的 Seq2Seq 模型，包含以下核心功能：

1. **RNN Seq2Seq 模型**：Encoder-Decoder 架构（LSTM），支持可选的 Attention 机制
2. **Transformer Seq2Seq 模型**：自建核心组件（Positional Encoding、Multi-Head Attention、FFN、残差连接、Layer Normalization）
3. **模型对比分析**：在相同参数量下对比两种模型的性能
4. **生成优化**：Beam Search、长度惩罚等解码策略

## 项目结构

```
workspace/
├── config.py           # 配置文件
├── data_utils.py       # 数据预处理模块
├── models.py           # 模型定义（RNN、Transformer）
├── train.py            # 训练循环与评估
├── evaluate.py         # 评估指标（BLEU、ROUGE-L、BERTScore）
├── main.py             # 主实验脚本
├── requirements.txt    # 依赖包
├── README.md           # 本文件
├── data/               # 数据集（需自行下载）
├── results/            # 实验结果（自动生成）
├── figures/            # 可视化图表（自动生成）
└── models/             # 模型权重（自动生成）
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA（可选，支持 CPU 训练）

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据准备

本项目使用 **Multi30k** 数据集（英文-德文翻译）。

### 方法一：自动下载（推荐）

首次运行时，代码会自动从 Hugging Face 下载数据集

### 方法二：手动下载

1. 访问 [Multi30k Dataset](https://huggingface.co/datasets/bentrevett/multi30k)
2. 下载数据集并保存到 `data/` 目录
3. 确保目录结构如下：

```
data/
├── train/
├── validation/
└── test/
```

## 运行实验

### 快速开始

```bash
python main.py
```

这将执行完整的实验流程：

1. 加载数据并构建词表
2. 训练 RNN Seq2Seq 模型（带 Attention）
3. 训练 Transformer Seq2Seq 模型
4. 在测试集上评估两个模型
5. 生成可视化图表和对比结果

### 自定义配置

编辑 `config.py` 文件调整参数：

```python
class Config:
    EMBED_DIM = 256          # 词嵌入维度
    HIDDEN_DIM = 256         # RNN 隐藏层维度
    NUM_LAYERS = 2           # 编码器/解码器层数
    BATCH_SIZE = 64          # 批大小
    LR = 1e-3                # 学习率
    EPOCHS = 20              # 训练轮数
    # ... 更多配置
```

## 实验结果

### 模型架构对比


| 模型                    | 参数量 | 特点                          |
| ----------------------- | ------ | ----------------------------- |
| RNN Seq2Seq + Attention | ~3M    | 双向 LSTM，Bahdanau Attention |
| Transformer Seq2Seq     | ~3M    | 自建 Transformer，4 头注意力  |

### 评估指标

- **BLEU-1/2/4**：n-gram 精确率
- **ROUGE-L**：最长公共子序列
- **BERTScore**：基于 BERT 的语义相似度

### 输出文件

实验完成后生成：

- `results/experiment_results.json`：完整实验结果
- `results/rnn_seq2seq_best.pt`：最佳 RNN 模型
- `results/transformer_seq2seq_best.pt`：最佳 Transformer 模型
- `figures/training_curves.png`：训练曲线
- `figures/grad_norms.png`：梯度范数变化
- `figures/model_comparison.png`：模型对比图

## 加分项实现

### 1. RNN + Attention

- 实现了 Bahdanau Attention（加性注意力）
- 与基础 RNN 模型对比分析

### 2. 自建 Transformer

- 独立实现所有核心组件：
  - Positional Encoding（位置编码）
  - Multi-Head Attention（多头注意力）
  - Position-wise FFN（前馈网络）
  - Residual Connections（残差连接）
  - Layer Normalization（层归一化）

### 3. 生成质量优化

- **Beam Search**：支持 beam_width 和长度惩罚
- **Teacher Forcing**：训练时动态调整比例
- **Learning Rate Scheduling**：ReduceLROnPlateau

### 4. 可视化分析

- 训练损失曲线
- 验证集性能曲线
- 梯度范数监控
- 模型性能雷达图

## 实验说明

### 数据预处理

- 使用简单的基于空格的 tokenization
- 构建统一词表（最大 8000 词）
- 序列截断：源句最长 20，目标句最长 25

### 训练策略

- 优化器：Adam
- 损失函数：CrossEntropyLoss（忽略 padding）
- 梯度裁剪：防止梯度爆炸
- Early Stopping： patience=5

### 评估方法

- **Greedy Decoding**：每步选择概率最大的 token
- **Beam Search**：保留多个候选序列，考虑长度惩罚

## 参考文献

1. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural machine translation by jointly learning to align and translate. arXiv preprint arXiv:1409.0473.
2. Vaswani, A., et al. (2017). Attention is all you need. Advances in neural information processing systems, 30.
3. Luong, M. T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. arXiv preprint arXiv:1508.04025.
4. Zhang, Y., et al. (2020). BERTScore: Evaluating text generation with BERT. ICLR 2020.
