"""
Seq2Seq 模型定义
包含：RNN Seq2Seq, RNN+Attention, Transformer (自建)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# 加性注意力
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim, enc_dim):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, enc_dim, bias=False)
        self.W2 = nn.Linear(enc_dim, enc_dim, bias=False)
        self.v = nn.Linear(enc_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, src_mask=None):
        decoder_hidden_expanded = decoder_hidden.unsqueeze(1)
        
        energy = torch.tanh(self.W1(decoder_hidden_expanded) + self.W2(encoder_outputs))
        attention = self.v(energy).squeeze(-1)

        if src_mask is not None:
            attention = attention.masked_fill(src_mask.squeeze(1), -1e9)

        attention_weights = F.softmax(attention, dim=-1)
        
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        return context.squeeze(1), attention_weights


# 点积注意力
class LuongAttention(nn.Module):
    def __init__(self, hidden_dim, enc_dim):
        super().__init__()
        self.general = nn.Linear(hidden_dim, enc_dim, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, src_mask=None):
        decoder_hidden_proj = self.general(decoder_hidden).unsqueeze(1)
        attention = torch.bmm(decoder_hidden_proj, encoder_outputs.transpose(1, 2)).squeeze(1)

        if src_mask is not None:
            attention = attention.masked_fill(src_mask, -1e9)

        attention_weights = F.softmax(attention, dim=-1)
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attention_weights


class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2,
                 dropout=0.3, rnn_type='LSTM', bidirectional=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.bidirectional = bidirectional

        rnn_cls = nn.LSTM if rnn_type.upper() == 'LSTM' else nn.GRU
        self.rnn = rnn_cls(
            embed_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True, bidirectional=bidirectional
        )

        self.num_directions = 2 if bidirectional else 1

    def forward(self, src, src_lens):
        embedded = self.dropout(self.embedding(src))

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.rnn(packed)

        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)

        if self.bidirectional:
            if isinstance(hidden, tuple):
                h, c = hidden
                h = h.view(self.rnn.num_layers, self.num_directions, -1, self.rnn.hidden_size)
                c = c.view(self.rnn.num_layers, self.num_directions, -1, self.rnn.hidden_size)
                hidden = (torch.cat([h[-1, 0], h[-1, 1]], dim=-1),
                          torch.cat([c[-1, 0], c[-1, 1]], dim=-1))
            else:
                hidden = hidden.view(self.rnn.num_layers, self.num_directions, -1, self.rnn.hidden_size)
                hidden = torch.cat([hidden[-1, 0], hidden[-1, 1]], dim=-1)
        
        return outputs, hidden


class AttentionDecoderRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, enc_dim, num_layers=2,
                 dropout=0.3, rnn_type='LSTM', attention_type='bahdanau',
                 max_len=25, teacher_forcing_ratio=0.5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enc_dim = enc_dim
        self.max_len = max_len
        self.teacher_forcing_ratio = teacher_forcing_ratio
        self.rnn_type = rnn_type.upper()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        rnn_cls = nn.LSTM if self.rnn_type == 'LSTM' else nn.GRU
        self.rnn = rnn_cls(
            embed_dim + enc_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        if attention_type == 'bahdanau':
            self.attention = BahdanauAttention(hidden_dim, enc_dim)
        else:
            self.attention = LuongAttention(hidden_dim, enc_dim)

        self.output_layer = nn.Linear(hidden_dim + enc_dim, vocab_size)

    def init_hidden(self, enc_hidden, batch_size):
        if self.rnn_type == 'LSTM':
            return (torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=enc_hidden[0].device),
                    torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=enc_hidden[0].device))
        return torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=enc_hidden.device)

    def forward(self, tgt, enc_outputs, enc_hidden, src_mask=None, teacher_forcing=True):
        batch_size = tgt.size(0)
        tgt_len = tgt.size(1)

        decoder_hidden = self.init_hidden(enc_hidden, batch_size)

        sos_input = tgt[:, 0:1]
        decoder_input = sos_input

        outputs = []
        attention_weights_list = []

        for t in range(tgt_len):
            embedded = self.dropout(self.embedding(decoder_input))
            
            if embedded.dim() == 2:
                embedded = embedded.unsqueeze(1)

            if isinstance(decoder_hidden, tuple):
                last_hidden = decoder_hidden[0][-1]
            else:
                last_hidden = decoder_hidden[-1]

            context, attn_weights = self.attention(last_hidden, enc_outputs, src_mask)
            attention_weights_list.append(attn_weights)

            rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)

            if self.rnn_type == 'LSTM':
                embedded, decoder_hidden = self.rnn(rnn_input, decoder_hidden)
            else:
                embedded, decoder_hidden = self.rnn(rnn_input, decoder_hidden)

            output = self.output_layer(torch.cat([embedded.squeeze(1), context], dim=-1))
            outputs.append(output)

            if teacher_forcing and torch.rand(1).item() < self.teacher_forcing_ratio:
                if t + 1 < tgt_len:
                    decoder_input = tgt[:, t + 1:t + 2]
                else:
                    break
            else:
                predicted = output.argmax(dim=-1)
                decoder_input = predicted

        return torch.stack(outputs, dim=1), torch.stack(attention_weights_list, dim=1)


class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, enc_dim, num_layers=2,
                 dropout=0.3, rnn_type='LSTM', max_len=25, teacher_forcing_ratio=0.5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enc_dim = enc_dim
        self.max_len = max_len
        self.teacher_forcing_ratio = teacher_forcing_ratio
        self.rnn_type = rnn_type.upper()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        rnn_cls = nn.LSTM if self.rnn_type == 'LSTM' else nn.GRU
        self.rnn = rnn_cls(
            embed_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        self.output_layer = nn.Linear(hidden_dim + enc_dim, vocab_size)

    def init_hidden(self, enc_hidden, batch_size):
        if self.rnn_type == 'LSTM':
            return (torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=enc_hidden[0].device),
                    torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=enc_hidden[0].device))
        return torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=enc_hidden.device)

    def forward(self, tgt, enc_outputs, enc_hidden, src_mask=None, teacher_forcing=True):
        batch_size = tgt.size(0)
        tgt_len = tgt.size(1)

        decoder_hidden = self.init_hidden(enc_hidden, batch_size)

        context = enc_outputs.mean(dim=1)

        sos_input = tgt[:, 0:1]
        decoder_input = sos_input

        outputs = []

        for t in range(tgt_len):
            embedded = self.dropout(self.embedding(decoder_input))
            embedded, decoder_hidden = self.rnn(embedded, decoder_hidden)

            output = self.output_layer(torch.cat([embedded.squeeze(1), context], dim=-1))
            outputs.append(output)

            if teacher_forcing and torch.rand(1).item() < self.teacher_forcing_ratio:
                if t + 1 < tgt_len:
                    decoder_input = tgt[:, t + 1:t + 2]
                else:
                    break
            else:
                predicted = output.argmax(dim=-1)
                decoder_input = predicted

        return torch.stack(outputs, dim=1)


class RNNSeq2Seq(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2,
                 dropout=0.3, rnn_type='LSTM', bidirectional=True,
                 use_attention=True, attention_type='bahdanau',
                 teacher_forcing_ratio=0.5, max_tgt_len=25):
        super().__init__()
        enc_dim = hidden_dim * (2 if bidirectional else 1)

        self.encoder = EncoderRNN(
            vocab_size, embed_dim, hidden_dim, num_layers,
            dropout, rnn_type, bidirectional
        )

        if use_attention:
            self.decoder = AttentionDecoderRNN(
                vocab_size, embed_dim, hidden_dim, enc_dim, num_layers,
                dropout, rnn_type, attention_type, max_tgt_len, teacher_forcing_ratio
            )
        else:
            self.decoder = DecoderRNN(
                vocab_size, embed_dim, hidden_dim, enc_dim, num_layers,
                dropout, rnn_type, max_tgt_len, teacher_forcing_ratio
            )

        self.use_attention = use_attention

    def forward(self, src, src_lens, tgt, teacher_forcing=True):
        src_mask = (src == 0).unsqueeze(1)

        enc_outputs, enc_hidden = self.encoder(src, src_lens)
        outputs, attn_weights = self.decoder(
            tgt, enc_outputs, enc_hidden, src_mask, teacher_forcing
        )
        return outputs, attn_weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        Q = self.w_q(query).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        return self.w_o(attn_output), attn_weights


class PositionWiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.feed_forward = PositionWiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        attn_output, _ = self.self_attn(src, src, src, src_mask)
        src = self.norm1(src + self.dropout(attn_output))

        ff_output = self.feed_forward(src)
        src = self.norm2(src + self.dropout(ff_output))

        return src


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.multi_head_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.feed_forward = PositionWiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        attn_output, _ = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = self.norm1(tgt + self.dropout(attn_output))

        attn_output, _ = self.multi_head_attn(tgt, memory, memory, memory_mask)
        tgt = self.norm2(tgt + self.dropout(attn_output))

        ff_output = self.feed_forward(tgt)
        tgt = self.norm3(tgt + self.dropout(ff_output))

        return tgt


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, d_ff,
                 max_len=5000, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, src_mask=None):
        x = self.pos_encoding(self.embedding(src))
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, d_ff,
                 max_len=5000, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        x = self.pos_encoding(self.embedding(tgt))
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        x = self.norm(x)
        return self.output_layer(x)


class TransformerSeq2Seq(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=3,
                 d_ff=512, max_len=5000, dropout=0.1):
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size, d_model, nhead, num_layers, d_ff, max_len, dropout
        )
        self.decoder = TransformerDecoder(
            vocab_size, d_model, nhead, num_layers, d_ff, max_len, dropout
        )
        self.d_model = d_model

    def forward(self, src, src_lens, tgt, tgt_mask=None):
        src_mask = (src != 0)
        
        src_mask_enc = src_mask.unsqueeze(1).unsqueeze(2)
        
        tgt_len = tgt.size(1)
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device))
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        
        tgt_pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)
        
        tgt_mask_combined = causal_mask * tgt_pad_mask

        memory = self.encoder(src, src_mask_enc)
        outputs = self.decoder(tgt, memory, tgt_mask_combined, src_mask_enc)

        return outputs, None