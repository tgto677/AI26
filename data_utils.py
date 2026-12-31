import os
import re
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from datasets import load_dataset, load_from_disk


class Vocab:
    PAD = '<pad>'
    SOS = '<sos>'
    EOS = '<eos>'
    UNK = '<unk>'

    def __init__(self, max_size=8000, min_freq=2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.itos = [self.PAD, self.SOS, self.EOS, self.UNK]  # 0, 1, 2, 3
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    @property
    def pad_idx(self):
        return 0

    @property
    def sos_idx(self):
        return 1

    @property
    def eos_idx(self):
        return 2

    @property
    def unk_idx(self):
        return 3

    def __len__(self):
        return len(self.itos)

    def build(self, all_tokens):
        counter = Counter(all_tokens)
        # 按词频排序，保留 top max_size - 4（special tokens 除外）
        vocab_size = self.max_size - 4
        most_common = counter.most_common(vocab_size)
        for word, freq in most_common:
            if freq < self.min_freq:
                break
            if word not in self.stoi:
                self.stoi[word] = len(self.itos)
                self.itos.append(word)
        return self

    def encode(self, tokens, add_eos=True):
        ids = [self.stoi.get(t, self.unk_idx) for t in tokens]
        if add_eos:
            ids.append(self.eos_idx)
        return ids

    def decode(self, ids, skip_special=True):
        tokens = []
        for idx in ids:
            if idx >= len(self.itos):
                continue
            tok = self.itos[idx]
            if tok in (self.PAD, self.SOS, self.EOS):
                if not skip_special:
                    tokens.append(tok)
                continue
            tokens.append(tok)
        return tokens

    def decode_string(self, ids):
        return ' '.join(self.decode(ids))


def tokenize(text):
    text = text.lower().strip()
    # 在标点符号两侧添加空格
    text = re.sub(r'([.,!?;:\'"])', r' \1 ', text)
    # 分割并过滤空字符串
    tokens = [t for t in text.split() if t]
    return tokens


class Seq2SeqDataset(Dataset):
    def __init__(self, src_texts, tgt_texts, src_vocab, tgt_vocab,
                 max_src_len=20, max_tgt_len=25):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.src_encoded = []
        self.tgt_encoded = []

        for src_text, tgt_text in zip(src_texts, tgt_texts):
            src_tokens = tokenize(src_text)
            tgt_tokens = tokenize(tgt_text)

            src_ids = src_vocab.encode(src_tokens[:max_src_len], add_eos=True)
            tgt_ids = tgt_vocab.encode(tgt_tokens[:max_tgt_len - 1], add_eos=True)

            tgt_ids = [tgt_vocab.sos_idx] + tgt_ids

            self.src_encoded.append(src_ids)
            self.tgt_encoded.append(tgt_ids)

    def __len__(self):
        return len(self.src_encoded)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.src_encoded[idx], dtype=torch.long),
            torch.tensor(self.tgt_encoded[idx], dtype=torch.long),
        )


def make_collate(pad_idx=0):
    def collate(batch):
        src_batch, tgt_batch = zip(*batch)
        src_lens = torch.tensor([len(s) for s in src_batch])
        tgt_lens = torch.tensor([len(t) for t in tgt_batch])

        src_padded = torch.nn.utils.rnn.pad_sequence(
            src_batch, batch_first=True, padding_value=pad_idx
        )
        tgt_padded = torch.nn.utils.rnn.pad_sequence(
            tgt_batch, batch_first=True, padding_value=pad_idx
        )
        return src_padded, src_lens, tgt_padded, tgt_lens

    return collate


def load_multi30k(data_dir):
    root_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(root_dir, 'data')
    if not os.path.exists(data_dir):
        ds = load_dataset("bentrevett/multi30k")
        ds.save_to_disk(data_dir)
    else:
        ds = load_from_disk(data_dir)
    splits = {}
    for name in ['train', 'validation', 'test']:
        df = ds[name].to_pandas()
        splits[name] = (df['en'].tolist(), df['de'].tolist())
    return splits


def build_vocab(splits, max_size=8000, min_freq=2):
    all_tokens = []
    for src_texts, tgt_texts in splits.values():
        for t in src_texts:
            all_tokens.extend(tokenize(t))
        for t in tgt_texts:
            all_tokens.extend(tokenize(t))

    vocab = Vocab(max_size=max_size, min_freq=min_freq)
    vocab.build(all_tokens)
    return vocab


def create_dataloaders(splits, vocab, batch_size=64, max_src_len=20, max_tgt_len=25):
    datasets = {}
    loaders = {}
    collate_fn = make_collate(vocab.pad_idx)

    for split_name, (src_texts, tgt_texts) in splits.items():
        ds = Seq2SeqDataset(
            src_texts, tgt_texts, vocab, vocab,
            max_src_len=max_src_len, max_tgt_len=max_tgt_len
        )
        datasets[split_name] = ds
        loaders[split_name] = DataLoader(
            ds, batch_size=batch_size,
            shuffle=(split_name == 'train'),
            collate_fn=collate_fn,
            num_workers=0,
        )

    return datasets, loaders


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)