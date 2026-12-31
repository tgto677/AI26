import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data_utils import (
    load_multi30k, build_vocab, create_dataloaders,
    count_parameters, tokenize
)
from models import RNNSeq2Seq, TransformerSeq2Seq
from train import train_model, generate_greedy, generate_beam_search
from evaluate import batch_decode, evaluate_predictions, print_metrics


# 设置随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# 绘制训练曲线
def plot_training_curves(histories, figure_dir, model_names):
    os.makedirs(figure_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for name, hist in zip(model_names, histories):
        epochs = range(1, len(hist['train_loss']) + 1)
        axes[0].plot(epochs, hist['train_loss'], label=name, linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Training Loss', fontsize=12)
    axes[0].set_title('Training Loss Curves', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    for name, hist in zip(model_names, histories):
        epochs = range(1, len(hist['val_loss']) + 1)
        axes[1].plot(epochs, hist['val_loss'], label=name, linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Validation Loss', fontsize=12)
    axes[1].set_title('Validation Loss Curves', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    for name, hist in zip(model_names, histories):
        epochs = range(1, len(hist['epoch_times']) + 1)
        axes[2].plot(epochs, hist['epoch_times'], label=name, linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Time per Epoch (s)', fontsize=12)
    axes[2].set_title('Training Speed', fontsize=14)
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(figure_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Training curves saved to {save_path}')


def plot_grad_norms(histories, figure_dir, model_names):
    """绘制梯度范数变化"""
    os.makedirs(figure_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, hist in zip(model_names, histories):
        epochs = range(1, len(hist['grad_norms']) + 1)
        ax.plot(epochs, hist['grad_norms'], label=name, linewidth=2, alpha=0.7)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Gradient Norm', fontsize=12)
    ax.set_title('Gradient Norm During Training', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    save_path = os.path.join(figure_dir, 'grad_norms.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Gradient norms saved to {save_path}')


# 绘制热力图
def plot_attention_heatmap(attn_weights, src_tokens, tgt_tokens, figure_dir, sample_idx=0):
    os.makedirs(figure_dir, exist_ok=True)

    if attn_weights is None:
        return

    attn = attn_weights[sample_idx].cpu().numpy()

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(attn, cmap='Blas', aspect='auto')
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_yticklabels(tgt_tokens, fontsize=9)

    ax.set_xlabel('Source Tokens', fontsize=12)
    ax.set_ylabel('Target Tokens', fontsize=12)
    ax.set_title('Attention Heatmap', fontsize=14)

    plt.tight_layout()
    save_path = os.path.join(figure_dir, 'attention_heatmap.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Attention heatmap saved to {save_path}')


# 绘制模型对比图
def compare_models(results, figure_dir, model_names):
    os.makedirs(figure_dir, exist_ok=True)

    metrics = ['BLEU-1', 'BLEU-2', 'BLEU-4', 'ROUGE-L', 'BERTScore-F1']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(metrics))
    width = 0.35

    for i, (name, result) in enumerate(results.items()):
        values = [result.get(m, 0) for m in metrics]
        axes[0].bar(x + i * width, values, width, label=name)

    axes[0].set_xlabel('Metric', fontsize=12)
    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_title('Model Comparison', fontsize=14)
    axes[0].set_xticks(x + width / 2)
    axes[0].set_xticklabels(metrics, fontsize=10)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3, axis='y')

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    ax = fig.add_subplot(122, polar=True)

    for name, result in results.items():
        values = [result.get(m, 0) for m in metrics]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=name)
        ax.fill(angles, values, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title('Performance Radar', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

    plt.tight_layout()
    save_path = os.path.join(figure_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Model comparison saved to {save_path}')


# 生成样本并保存
def generate_samples(model, dataloader, vocab, device, num_samples=5,
                     beam_width=1, length_penalty=0.6):
    samples = []
    count = 0

    model.eval()
    with torch.no_grad():
        for src, src_lens, tgt, tgt_lens in dataloader:
            if count >= num_samples:
                break

            src = src.to(device)
            src_lens = src_lens.to(device)

            if beam_width == 1:
                gen_ids = generate_greedy(model, src, src_lens, vocab, 25, device)
            else:
                gen_ids_list = generate_beam_search(
                    model, src, src_lens, vocab, 25,
                    beam_width, length_penalty, device
                )
                gen_ids = torch.tensor(gen_ids_list, device=device)

            for i in range(min(num_samples - count, src.size(0))):
                src_text = vocab.decode_string(src[i].cpu().tolist())
                ref_text = vocab.decode_string(tgt[i].cpu().tolist())
                pred_text = vocab.decode_string(gen_ids[i].cpu().tolist())

                samples.append({
                    'source': src_text,
                    'reference': ref_text,
                    'prediction': pred_text
                })
                count += 1

                if count >= num_samples:
                    break

    return samples


def main():
    print('=' * 70)
    print('Seq2Seq 实验 - Multi30k 英文-德文翻译')
    print('快速版本 - 预计运行时间 < 30分钟')
    print('=' * 70)

    Config.ensure_dirs()
    set_seed(Config.SEED)

    print('\n[1/6] 加载数据...')
    splits = load_multi30k(Config.DATA_DIR)
    print(f'  Train: {len(splits["train"][0])} samples')
    print(f'  Validation: {len(splits["validation"][0])} samples')
    print(f'  Test: {len(splits["test"][0])} samples')

    print('\n[2/6] 构建词表...')
    vocab = build_vocab(splits, Config.MAX_VOCAB_SIZE, Config.MIN_FREQ)
    print(f'  Vocabulary size: {len(vocab)}')

    print('\n[3/6] 创建 DataLoader...')
    datasets, loaders = create_dataloaders(
        splits, vocab, Config.BATCH_SIZE,
        Config.MAX_SRC_LEN, Config.MAX_TGT_LEN
    )
    print(f'  Batch size: {Config.BATCH_SIZE}')
    print(f'  Train batches: {len(loaders["train"])}')

    print('\n[4/6] 训练 RNN Seq2Seq...')
    print('-' * 70)

    rnn_model = RNNSeq2Seq(
        vocab_size=len(vocab),
        embed_dim=Config.EMBED_DIM,
        hidden_dim=Config.HIDDEN_DIM,
        num_layers=Config.NUM_LAYERS,
        dropout=Config.DROPOUT,
        rnn_type=Config.RNN_TYPE,
        bidirectional=Config.BIDIRECTIONAL,
        use_attention=True,
        attention_type='bahdanau',
        teacher_forcing_ratio=0.5,
        max_tgt_len=Config.MAX_TGT_LEN,
    ).to(Config.DEVICE)

    rnn_params = count_parameters(rnn_model)
    print(f'RNN Seq2Seq parameters: {rnn_params:,}')

    rnn_criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, reduction='mean')
    rnn_optimizer = optim.Adam(
        rnn_model.parameters(),
        lr=Config.LR,
        weight_decay=Config.WEIGHT_DECAY
    )

    start_time = time.time()
    rnn_history = train_model(
        rnn_model, loaders['train'], loaders['validation'],
        rnn_criterion, rnn_optimizer, Config.DEVICE,
        epochs=Config.EPOCHS, patience=Config.PATIENCE,
        model_type='rnn', grad_clip=Config.GRAD_CLIP,
        teacher_forcing_ratio=0.5,
        result_dir=Config.RESULT_DIR, model_name='rnn_seq2seq'
    )
    rnn_time = time.time() - start_time
    print(f'RNN 训练完成，用时: {rnn_time/60:.2f} 分钟')

    print('\n[5/6] 训练 Transformer Seq2Seq...')
    print('-' * 70)

    tf_model = TransformerSeq2Seq(
        vocab_size=len(vocab),
        d_model=Config.TF_D_MODEL,
        nhead=Config.TF_NHEAD,
        num_layers=Config.TF_NUM_LAYERS,
        d_ff=Config.TF_DFF,
        max_len=5000,
        dropout=Config.TF_DROPOUT,
    ).to(Config.DEVICE)

    tf_params = count_parameters(tf_model)
    print(f'Transformer Seq2Seq parameters: {tf_params:,}')
    print(f'Parameter ratio (Transformer/RNN): {tf_params/rnn_params:.2f}')

    tf_criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, reduction='mean')
    tf_optimizer = optim.Adam(
        tf_model.parameters(),
        lr=Config.LR,
        weight_decay=Config.WEIGHT_DECAY
    )

    start_time = time.time()
    tf_history = train_model(
        tf_model, loaders['train'], loaders['validation'],
        tf_criterion, tf_optimizer, Config.DEVICE,
        epochs=Config.EPOCHS, patience=Config.PATIENCE,
        model_type='transformer', grad_clip=Config.GRAD_CLIP,
        result_dir=Config.RESULT_DIR, model_name='transformer_seq2seq'
    )
    tf_time = time.time() - start_time
    print(f'Transformer 训练完成，用时: {tf_time/60:.2f} 分钟')

    print('\n[6/6] 评估与对比...')
    print('-' * 70)

    rnn_ckpt = torch.load(
        os.path.join(Config.RESULT_DIR, 'rnn_seq2seq_best.pt'),
        map_location=Config.DEVICE
    )
    rnn_model.load_state_dict(rnn_ckpt['model_state_dict'])

    tf_ckpt = torch.load(
        os.path.join(Config.RESULT_DIR, 'transformer_seq2seq_best.pt'),
        map_location=Config.DEVICE
    )
    tf_model.load_state_dict(tf_ckpt['model_state_dict'])

    print('\nTesting RNN Seq2Seq (Greedy Decoding)...')
    rnn_refs, rnn_preds = batch_decode(
        rnn_model, loaders['test'], vocab, Config.DEVICE,
        beam_width=1, max_len=Config.MAX_TGT_LEN
    )
    rnn_metrics = evaluate_predictions(rnn_refs, rnn_preds, Config.BERT_MODEL)
    print_metrics(rnn_metrics, 'RNN Seq2Seq + Attention')

    print('\nTesting Transformer Seq2Seq (Greedy Decoding)...')
    tf_refs, tf_preds = batch_decode(
        tf_model, loaders['test'], vocab, Config.DEVICE,
        beam_width=1, max_len=Config.MAX_TGT_LEN
    )
    tf_metrics = evaluate_predictions(tf_refs, tf_preds, Config.BERT_MODEL)
    print_metrics(tf_metrics, 'Transformer Seq2Seq')

    print('\n生成可视化图表...')
    histories = [rnn_history, tf_history]
    model_names = ['RNN+Attention', 'Transformer']

    plot_training_curves(histories, Config.FIGURE_DIR, model_names)
    plot_grad_norms(histories, Config.FIGURE_DIR, model_names)

    all_results = {
        'RNN+Attention (Greedy)': rnn_metrics,
        'Transformer (Greedy)': tf_metrics,
    }
    compare_models(all_results, Config.FIGURE_DIR, list(all_results.keys()))

    print('\n生成翻译样本...')
    rnn_samples = generate_samples(
        rnn_model, loaders['validation'], vocab, Config.DEVICE,
        num_samples=3, beam_width=1
    )
    tf_samples = generate_samples(
        tf_model, loaders['validation'], vocab, Config.DEVICE,
        num_samples=3, beam_width=1
    )

    print('\n保存实验结果...')
    results = {
        'config': {
            'rnn_params': rnn_params,
            'transformer_params': tf_params,
            'param_ratio': tf_params / rnn_params,
            'vocab_size': len(vocab),
            'embed_dim': Config.EMBED_DIM,
            'hidden_dim': Config.HIDDEN_DIM,
            'num_layers': Config.NUM_LAYERS,
        },
        'training_time': {
            'rnn_minutes': rnn_time / 60,
            'transformer_minutes': tf_time / 60,
            'total_minutes': (rnn_time + tf_time) / 60,
        },
        'rnn_metrics': rnn_metrics,
        'transformer_metrics': tf_metrics,
        'training_history': {
            'rnn': {k: v for k, v in rnn_history.items() if k != 'patience_counter'},
            'transformer': {k: v for k, v in tf_history.items() if k != 'patience_counter'},
        },
        'samples': {
            'rnn': rnn_samples,
            'transformer': tf_samples,
        },
        'timestamp': datetime.now().isoformat(),
    }

    results_path = os.path.join(Config.RESULT_DIR, 'experiment_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    total_time = (rnn_time + tf_time) / 60
    print(f'\n实验完成！')
    print(f'总训练时间: {total_time:.2f} 分钟')
    print(f'结果保存在: {Config.RESULT_DIR}')
    print(f'可视化图表保存在: {Config.FIGURE_DIR}')
    print('=' * 70)


if __name__ == '__main__':
    main()