import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.nn.utils import clip_grad_norm_


def create_mask(src, tgt, pad_idx=0):
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)

    tgt_len = tgt.size(1)
    causal = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device))
    
    tgt_mask = tgt_pad_mask * causal.unsqueeze(0).unsqueeze(0)

    return src_mask, tgt_mask


class Trainer:
    def __init__(self, model, criterion, optimizer, device,
                 grad_clip=1.0, model_type='rnn'):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.grad_clip = grad_clip
        self.model_type = model_type

    def train_epoch(self, dataloader, epoch, teacher_forcing_ratio=0.5):
        self.model.train()
        total_loss = 0
        num_batches = 0
        grad_norms = []

        for batch_idx, (src, src_lens, tgt, tgt_lens) in enumerate(dataloader):
            src = src.to(self.device)
            src_lens = src_lens.to(self.device)
            tgt = tgt.to(self.device)
            tgt_lens = tgt_lens.to(self.device)

            self.optimizer.zero_grad()

            if self.model_type == 'rnn':
                tf_ratio = max(0.0, teacher_forcing_ratio - epoch * 0.02)
                outputs, attn_weights = self.model(
                    src, src_lens, tgt, teacher_forcing=(np.random.rand() < tf_ratio)
                )
            else:
                src_mask, tgt_mask = create_mask(src, tgt)
                outputs, _ = self.model(src, src_lens, tgt, tgt_mask)

            vocab_size = outputs.size(-1)
            
            loss = self.criterion(
                outputs[:, :-1].reshape(-1, vocab_size),
                tgt[:, 1:].reshape(-1)
            )

            loss.backward()

            if self.grad_clip > 0:
                grad_norm = clip_grad_norm_(self.model.parameters(), self.grad_clip)
                grad_norms.append(grad_norm.item())

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        avg_grad_norm = np.mean(grad_norms) if grad_norms else 0

        return avg_loss, avg_grad_norm

    def evaluate(self, dataloader, vocab, max_len=25):
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for src, src_lens, tgt, tgt_lens in dataloader:
                src = src.to(self.device)
                src_lens = src_lens.to(self.device)
                tgt = tgt.to(self.device)

                if self.model_type == 'rnn':
                    outputs, _ = self.model(src, src_lens, tgt, teacher_forcing=False)
                else:
                    src_mask, tgt_mask = create_mask(src, tgt)
                    outputs, _ = self.model(src, src_lens, tgt, tgt_mask)

                vocab_size = outputs.size(-1)
                loss = self.criterion(
                    outputs[:, :-1].reshape(-1, vocab_size),
                    tgt[:, 1:].reshape(-1)
                )

                total_loss += loss.item()
                num_batches += 1

        return total_loss / num_batches


def train_model(model, train_loader, val_loader, criterion, optimizer,
                device, epochs=20, patience=5, model_type='rnn',
                grad_clip=1.0, teacher_forcing_ratio=0.5,
                result_dir='results', model_name='model'):
    trainer = Trainer(model, criterion, optimizer, device, grad_clip, model_type)

    history = {
        'train_loss': [],
        'val_loss': [],
        'grad_norms': [],
        'epoch_times': [],
        'best_val_loss': float('inf'),
        'patience_counter': 0,
    }

    os.makedirs(result_dir, exist_ok=True)
    best_val_loss = float('inf')

    for epoch in range(epochs):
        start_time = time.time()

        train_loss, grad_norm = trainer.train_epoch(train_loader, epoch, teacher_forcing_ratio)
        epoch_time = time.time() - start_time

        val_loss = trainer.evaluate(val_loader, None)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['grad_norms'].append(grad_norm)
        history['epoch_times'].append(epoch_time)

        print(f'Epoch {epoch+1}/{epochs} | '
              f'Train Loss: {train_loss:.4f} | '
              f'Val Loss: {val_loss:.4f} | '
              f'Time: {epoch_time:.2f}s | '
              f'Grad Norm: {grad_norm:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history['patience_counter'] = 0
            history['best_val_loss'] = best_val_loss

            model_path = os.path.join(result_dir, f'{model_name}_best.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, model_path)
            print(f'  -> New best model saved (val_loss: {val_loss:.4f})')
        else:
            history['patience_counter'] += 1
            if history['patience_counter'] >= patience:
                print(f'Early stopping triggered at epoch {epoch+1}')
                break

    history_path = os.path.join(result_dir, f'{model_name}_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    return history


def generate_greedy(model, src, src_lens, vocab, max_len=25, device='cpu'):
    model.eval()
    batch_size = src.size(0)

    with torch.no_grad():
        is_transformer = hasattr(model, 'encoder') and hasattr(model, 'decoder') and \
                        not hasattr(model, 'use_attention')
        
        if is_transformer:
            src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
            memory = model.encoder(src, src_mask)
            tgt = torch.full((batch_size, 1), vocab.sos_idx, dtype=torch.long, device=device)
            
            for _ in range(max_len):
                tgt_len = tgt.size(1)
                causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=device))
                causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
                
                tgt_pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)
                tgt_mask_combined = causal_mask * tgt_pad_mask
                
                outputs = model.decoder(tgt, memory, tgt_mask_combined, src_mask)
                next_token = outputs[:, -1:].argmax(dim=-1)
                tgt = torch.cat([tgt, next_token], dim=1)

                if (next_token == vocab.eos_idx).all():
                    break
            
            return tgt
        else:
            enc_outputs, enc_hidden = model.encoder(src, src_lens)
            src_mask = (src == 0).unsqueeze(1)
            tgt_input = torch.full((batch_size, 1), vocab.sos_idx, dtype=torch.long, device=device)

            generated = []
            for _ in range(max_len):
                if model.use_attention:
                    outputs, _ = model.decoder(
                        tgt_input, enc_outputs, enc_hidden, src_mask, teacher_forcing=False
                    )
                else:
                    outputs = model.decoder(
                        tgt_input, enc_outputs, enc_hidden, src_mask, teacher_forcing=False
                    )

                next_token = outputs[:, -1:].argmax(dim=-1)
                generated.append(next_token)
                tgt_input = next_token

                if (next_token == vocab.eos_idx).all():
                    break

            tgt = torch.cat(generated, dim=1)

    return tgt


def generate_beam_search(model, src, src_lens, vocab, max_len=25,
                         beam_width=5, length_penalty=0.6, device='cpu'):
    model.eval()
    batch_size = src.size(0)
    all_results = []

    with torch.no_grad():
        for b in range(batch_size):
            src_b = src[b:b+1]
            src_lens_b = src_lens[b:b+1]

            if hasattr(model, 'encoder'):
                src_mask, _ = create_mask(src_b, src_b)
                memory = model.encoder(src_b, src_mask)

                beams = [(
                    torch.tensor([[vocab.sos_idx]], device=device),
                    0.0,
                    0
                )]
                completed = []

                for step in range(max_len):
                    all_beams = []

                    for beam_seq, beam_score, beam_len in beams:
                        if beam_seq[0, -1].item() == vocab.eos_idx:
                            completed.append((beam_seq, beam_score, beam_len))
                            continue

                        tgt_mask, _ = create_mask(beam_seq, beam_seq)
                        outputs = model.decoder(beam_seq, memory, tgt_mask, src_mask)
                        log_probs = torch.log_softmax(outputs[:, -1:], dim=-1)

                        topk_probs, topk_ids = log_probs.topk(beam_width)

                        for k in range(beam_width):
                            new_seq = torch.cat([beam_seq, topk_ids[:, k:k+1]], dim=1)
                            new_score = beam_score + topk_probs[0, k].item()
                            all_beams.append((new_seq, new_score, beam_len + 1))

                    if not all_beams:
                        break

                    all_beams.sort(key=lambda x: x[1], reverse=True)
                    beams = all_beams[:beam_width]

                    if len(completed) >= beam_width:
                        break

                completed.extend(beams)

                best_seq, best_score, best_len = max(
                    completed,
                    key=lambda x: x[1] / (max(x[2], 1) ** length_penalty)
                )
                all_results.append(best_seq[0].tolist())
            else:
                enc_outputs, enc_hidden = model.encoder(src_b, src_lens_b)
                src_mask = (src_b == 0).unsqueeze(1)

                beams = [(
                    torch.tensor([[vocab.sos_idx]], device=device),
                    0.0,
                    0
                )]
                completed = []

                for step in range(max_len):
                    all_beams = []

                    for beam_seq, beam_score, beam_len in beams:
                        if beam_seq[0, -1].item() == vocab.eos_idx:
                            completed.append((beam_seq, beam_score, beam_len))
                            continue

                        if model.use_attention:
                            outputs, _ = model.decoder(
                                beam_seq, enc_outputs, enc_hidden, src_mask, teacher_forcing=False
                            )
                        else:
                            outputs = model.decoder(
                                beam_seq, enc_outputs, enc_hidden, src_mask, teacher_forcing=False
                            )

                        log_probs = torch.log_softmax(outputs[:, -1:], dim=-1)
                        topk_probs, topk_ids = log_probs.topk(beam_width)

                        for k in range(beam_width):
                            new_seq = torch.cat([beam_seq, topk_ids[:, k:k+1]], dim=1)
                            new_score = beam_score + topk_probs[0, k].item()
                            all_beams.append((new_seq, new_score, beam_len + 1))

                    if not all_beams:
                        break

                    all_beams.sort(key=lambda x: x[1], reverse=True)
                    beams = all_beams[:beam_width]

                    if len(completed) >= beam_width:
                        break

                completed.extend(beams)
                best_seq, best_score, best_len = max(
                    completed,
                    key=lambda x: x[1] / (max(x[2], 1) ** length_penalty)
                )
                all_results.append(best_seq[0].tolist())

    return all_results