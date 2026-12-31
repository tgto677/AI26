import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from config import Config
from data_utils import load_multi30k, build_vocab, create_dataloaders
from models import RNNSeq2Seq, TransformerSeq2Seq
from train import generate_greedy

print('='*60)
print('测试 generate_greedy 函数')
print('='*60)

print('\n1. 加载数据...')
splits = load_multi30k(Config.DATA_DIR)
vocab = build_vocab(splits, max_size=1000, min_freq=2)
datasets, loaders = create_dataloaders(splits, vocab, batch_size=4)

src, src_lens, tgt, tgt_lens = next(iter(loaders['validation']))
print(f'src shape: {src.shape}')
print(f'src_lens shape: {src_lens.shape}')

print('\n2. 测试 RNN generate_greedy...')
rnn_model = RNNSeq2Seq(
    vocab_size=len(vocab),
    embed_dim=64,
    hidden_dim=64,
    num_layers=1,
    dropout=0.2,
    rnn_type='LSTM',
    bidirectional=True,
    use_attention=True,
    teacher_forcing_ratio=0.5,
)
rnn_model.eval()

try:
    gen_ids = generate_greedy(rnn_model, src, src_lens, vocab, max_len=10, device=Config.DEVICE)
    print(f'[OK] RNN generate_greedy 成功')
    print(f'生成结果 shape: {gen_ids.shape}')
    print(f'第一个样本: {vocab.decode_string(gen_ids[0].tolist())}')
except Exception as e:
    print(f'[ERROR] RNN generate_greedy 失败: {e}')
    import traceback
    traceback.print_exc()

print('\n3. 测试 Transformer generate_greedy...')
tf_model = TransformerSeq2Seq(
    vocab_size=len(vocab),
    d_model=64,
    nhead=4,
    num_layers=2,
    d_ff=128,
    dropout=0.2,
)
tf_model.eval()

try:
    gen_ids = generate_greedy(tf_model, src, src_lens, vocab, max_len=10, device=Config.DEVICE)
    print(f'[OK] Transformer generate_greedy 成功')
    print(f'生成结果 shape: {gen_ids.shape}')
    print(f'第一个样本: {vocab.decode_string(gen_ids[0].tolist())}')
except Exception as e:
    print(f'[ERROR] Transformer generate_greedy 失败: {e}')
    import traceback
    traceback.print_exc()

print('\n' + '='*60)
print('测试完成')
print('='*60)