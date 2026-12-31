import torch
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn


def compute_bleu(references, candidates, n_values=[1, 2, 4]):
    smooth = SmoothingFunction().method1
    scores = {}

    for n in n_values:
        weights = [1.0 / n] * n
        bleu_scores = []
        for ref, cand in zip(references, candidates):
            score = sentence_bleu(ref, cand, weights=weights, smoothing_function=smooth)
            bleu_scores.append(score)
        scores[f'BLEU-{n}'] = np.mean(bleu_scores)

    return scores


def compute_rouge_l(references, candidates):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    f1_scores = []

    for ref, cand in zip(references, candidates):
        ref_text = ' '.join(ref)
        cand_text = ' '.join(cand)
        scores = scorer.score(ref_text, cand_text)
        f1_scores.append(scores['rougeL'].fmeasure)

    return {'ROUGE-L': np.mean(f1_scores)}


def compute_bert_score(references, candidates, model_type='microsoft/deberta-large-mnli', lang='en'):
    ref_strings = [' '.join(ref) for ref in references]
    cand_strings = [' '.join(cand) for cand in candidates]

    P, R, F1 = bert_score_fn(
        cand_strings,
        ref_strings,
        model_type=model_type,
        lang=lang,
        verbose=False,
        rescale_with_baseline=False
    )

    return {
        'BERTScore-P': P.mean().item(),
        'BERTScore-R': R.mean().item(),
        'BERTScore-F1': F1.mean().item(),
    }


def evaluate_predictions(references, candidates, model_name='microsoft/deberta-large-mnli'):
    results = {}

    # BLEU
    bleu_scores = compute_bleu(references, candidates)
    results.update(bleu_scores)

    # ROUGE-L
    rouge_scores = compute_rouge_l(references, candidates)
    results.update(rouge_scores)

    # BERTScore
    try:
        bert_scores = compute_bert_score(references, candidates, model_name)
        results.update(bert_scores)
    except Exception as e:
        print(f'Warning: BERTScore computation failed: {e}')
        results['BERTScore-F1'] = 0.0

    return results


def batch_decode(model, dataloader, vocab, device, beam_width=1,
                 length_penalty=0.6, max_len=25):
    from train import generate_greedy, generate_beam_search

    all_preds = []
    all_refs = []

    model.eval()
    with torch.no_grad():
        for src, src_lens, tgt, tgt_lens in dataloader:
            src = src.to(device)
            src_lens = src_lens.to(device)

            if beam_width == 1:
                gen_ids = generate_greedy(model, src, src_lens, vocab, max_len, device)
            else:
                gen_ids_list = generate_beam_search(
                    model, src, src_lens, vocab, max_len,
                    beam_width, length_penalty, device
                )
                gen_ids = torch.tensor(gen_ids_list, device=device)

            for i in range(src.size(0)):
                pred_tokens = vocab.decode(gen_ids[i].cpu().tolist())
                ref_tokens = vocab.decode(tgt[i].cpu().tolist())
                all_preds.append(pred_tokens)
                all_refs.append(ref_tokens)

    return all_refs, all_preds


def print_metrics(metrics, model_name='Model'):
    print(f'\n{"="*50}')
    print(f'{model_name} 评估结果:')
    print(f'{"="*50}')
    for key, value in metrics.items():
        print(f'{key}: {value:.4f}')
    print(f'{"="*50}\n')