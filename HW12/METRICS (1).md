# Homework 12 — Measurement and analysis

SID4 and seed: 1980. Both experiments ran on a Tesla T4.

## GPTQ on WikiText-2

Base checkpoint: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`. Four-bit GPTQ used 64 seeded calibration blocks from WikiText-2 train and a group size of 128. Both runs scored the same 299,078-token test stream with overlapping 512-token windows and a stride of 256. Generation latency used one prompt and 32 new tokens per run, with five warm-ups and 30 timed runs.

| Configuration | Test perplexity | p50 / p95 latency (ms) | Peak GPU memory (GB) | Size on disk (MB) |
|---|---:|---:|---:|---:|
| Qwen3-0.6B FP16 | 22.439 | 1251.337 / 1653.911 | 1.211 | 1192.136 |
| Qwen3-0.6B 4-bit GPTQ | 26.188 | 2604.772 / 3186.841 | 0.599 | 541.920 |

Relative to FP16, GPTQ reduced peak GPU memory by 50.5% and disk size by 54.5%. Perplexity increased by 16.7%, and p50 and p95 latency increased by 108.2% and 92.7%, respectively.

## Knowledge distillation on AG News

The instructor-provided BERT teacher produced four logits for each of the 120,000 training examples. A seeded stratified split gave 114,000 examples for student training and 6,000 for validation. Each run started from `distilbert/distilbert-base-uncased` and trained for one epoch using AdamW, a learning rate of 2e-5, and batches of 32. The loss was α × CE + (1 − α) × T² × KL, with temperature applied to both sets of logits.

### Temperature sweep (α = 0.50)

| Temperature | Validation accuracy |
|---:|---:|
| 1 | 93.883% |
| **2** | **94.117%** |
| 5 | 93.867% |
| 10 | 93.933% |

### Loss-weight sweep (T = 2)

| α (cross-entropy weight) | Validation accuracy |
|---:|---:|
| 0.25 | 94.117% |
| 0.50 | 94.117% |
| 0.75 | 94.033% |

The sweep retained α = 0.25 because it was the first checkpoint to reach the tied best validation accuracy. Its logged mean training loss fell from 1.217701 at step 250 to 0.325738 at step 3,563. The executed Part 2 notebook contains the loss curve and training output.

### Held-out test comparison

Both models were evaluated on all 7,600 test examples with a maximum input length of 128 tokens. Latency used the same 100 seeded test texts, batch size one, and five warm-ups. Timing excluded tokenization and transfer to the GPU. Peak GPU memory is PyTorch's allocated memory during timed inference, including model weights. Disk size is the saved weight-file size.

| Configuration | Test accuracy | p50 / p95 latency (ms) | Peak GPU memory (GB) | Size on disk (MB) |
|---|---:|---:|---:|---:|
| BERT-base teacher | 94.434% | 9.298 / 12.184 | 0.453 | 437.965 |
| DistilBERT student (T = 2, α = 0.25) | 94.079% | 3.746 / 4.222 | 0.292 | 267.839 |

### Per-class accuracy and error analysis

| Class | Test examples | Teacher accuracy | Student accuracy | Accuracy drop (percentage points) |
|---|---:|---:|---:|---:|
| World | 1,900 | 94.895% | 95.316% | −0.421 |
| Sports | 1,900 | 98.842% | 98.368% | 0.474 |
| Business | 1,900 | 91.368% | 91.632% | −0.263 |
| Sci/Tech | 1,900 | 92.632% | 91.000% | **1.632** |

Sci/Tech had the largest drop. The teacher correctly classified 70 Sci/Tech examples that the student missed. The five examples below are identified by their headlines and zero-based AG News test row. The executed Part 2 notebook contains the full input text for each example.

| Test row | Headline | True label and teacher prediction | Student prediction |
|---:|---|---|---|
| 47 | Dell Exits Low-End China Consumer PC Market | Sci/Tech | Business |
| 258 | Ciena Posts a Loss, Forecasts Flat Sales | Sci/Tech | Business |
| 345 | Amazon to Buy Chinese Retailer Joyo.com | Sci/Tech | Business |
| 500 | Iran shuts reformist websites | Sci/Tech | World |
| 548 | ASCAP Shakes Down Burning Man for Music Royalties | Sci/Tech | Business |

All five headlines contain cues for another category. Four emphasize markets, earnings, an acquisition, or royalties, and the student classified them as Business. The website blocking story also has a clear political angle and was classified as World. These examples suggest that overlapping news topics contributed to the errors.

## Quantization versus distillation

GPTQ compressed the weights of the same Qwen model, while distillation trained a smaller DistilBERT student using the BERT teacher's outputs and the true labels. On WikiText-2, GPTQ cut peak GPU memory by 50.5% and disk size by 54.5%, while perplexity rose and median generation latency more than doubled. On AG News, distillation reduced median inference latency from 9.298 ms to 3.746 ms and peak GPU memory from 0.453 GB to 0.292 GB, with a 0.355 percentage-point accuracy drop. For a latency-bound deployment, I would consider distillation first because both median and tail latency fell in the classification benchmark. For a memory-bound deployment of the existing LLM, I would consider GPTQ first because it roughly halved peak GPU memory on the T4.
