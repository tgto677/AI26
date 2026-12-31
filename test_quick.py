import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from config import Config
from data_utils import load_multi30k, build_vocab, create_dataloaders, count_parameters
from models import RNNSeq2Seq, TransformerSeq2Seq

print('=' * 60)
print('快速测试：验证代码正确性')
print('=' * 60)

print('\n1. 加载数据...')
splits = load_multi30k(Config.DATA_DIR)
print(f'   [OK] 数据加载成功')
print(f'   Train: {len(splits["train"][0])} samples')

print('\n2. 构建词表...')
vocab = build_vocab(splits, max_size=2000, min_freq=2)
print(f'   [OK] 词表构建成功，大小: {len(vocab)}')

print('\n3. 创建 DataLoader...')
datasets, loaders = create_dataloaders(splits, vocab, batch_size=16)
print(f'   [OK] DataLoader 创建成功')
print(f'   Train batches: {len(loaders["train"])}')

print('\n4. 测试 RNN Seq2Seq 模型...')
rnn_model = RNNSeq2Seq(
    vocab_size=len(vocab),
    embed_dim=128,
    hidden_dim=128,
    num_layers=2,
    dropout=0.3,
    rnn_type='LSTM',
    bidirectional=True,
    use_attention=True,
    teacher_forcing_ratio=0.5,
)
rnn_params = count_parameters(rnn_model)
print(f'   [OK] RNN 模型创建成功')
print(f'   参数量: {rnn_params:,}')

print('\n5. 测试 Transformer 模型...')
tf_model = TransformerSeq2Seq(
    vocab_size=len(vocab),
    d_model=128,
    nhead=4,
    num_layers=2,
    d_ff=256,
    dropout=0.3,
)
tf_params = count_parameters(tf_model)
print(f'   [OK] Transformer 模型创建成功')
print(f'   参数量: {tf_params:,}')
print(f'   参数量比 (TF/RNN): {tf_params/rnn_params:.2f}')

print('\n6. 测试前向传播...')
sample_src, sample_src_lens, sample_tgt, sample_tgt_lens = next(iter(loaders['train']))
print(f'   Input shape: src={sample_src.shape}, tgt={sample_tgt.shape}')

rnn_model.eval()
with torch.no_grad():
    outputs, attn = rnn_model(sample_src, sample_src_lens, sample_tgt, teacher_forcing=False)
    print(f'   [OK] RNN 前向传播成功，输出形状: {outputs.shape}')

tf_model.eval()
with torch.no_grad():
    from train import create_mask
    src_mask, tgt_mask = create_mask(sample_src, sample_tgt)
    outputs, _ = tf_model(sample_src, sample_src_lens, sample_tgt, tgt_mask)
    print(f'   [OK] Transformer 前向传播成功，输出形状: {outputs.shape}')

print('\n7. 测试训练循环...')
criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
optimizer = torch.optim.Adam(rnn_model.parameters(), lr=1e-3)

rnn_model.train()
src, src_lens, tgt, tgt_lens = next(iter(loaders['train']))
optimizer.zero_grad()
outputs, _ = rnn_model(src, src_lens, tgt, teacher_forcing=True)
loss = criterion(outputs[:, :-1].reshape(-1, outputs.size(-1)), tgt[:, 1:].reshape(-1))
loss.backward()
optimizer.step()
print(f'   [OK] RNN 训练一步成功，loss: {loss.item():.4f}')

optimizer = torch.optim.Adam(tf_model.parameters(), lr=1e-3)
tf_model.train()
src_mask, tgt_mask = create_mask(src, tgt)
outputs, _ = tf_model(src, src_lens, tgt, tgt_mask)
loss = criterion(outputs[:, :-1].reshape(-1, outputs.size(-1)), tgt[:, 1:].reshape(-1))
loss.backward()
optimizer.step()
print(f'   [OK] Transformer 训练一步成功，loss: {loss.item():.4f}')

print('\n' + '=' * 60)
print('[SUCCESS] 所有测试通过！代码可以正常运行')
print('=' * 60)