# Text2Image Search - New Architecture

## Overview

Two-stage image search system based on **Embedding + Reranker** architecture, designed for 10K - 1M scale image retrieval.

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Query                               │
│                    (Text / Image)                               │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Stage 1: Embedding Recall                       │
│  ┌───────────────────┐    ┌────────────────────────────────┐   │
│  │ Qwen3-VL-Embedding│───▶│ FAISS Vector Index (772K imgs) │   │
│  │      (2B)         │    │   Approximate Nearest Neighbor │   │
│  └───────────────────┘    └────────────────────────────────┘   │
│                                                                 │
│  Speed: ~17s/batch (128 images)    Output: Top-K candidates    │
└─────────────────────────┬───────────────────────────────────────┘
                          │ Top 10-100 candidates
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Stage 2: Reranker Fine-Ranking                  │
│  ┌───────────────────┐                                         │
│  │ Qwen3-VL-Reranker │  Cross-attention scoring                │
│  │      (2B)         │  Image-Query relevance                  │
│  └───────────────────┘                                         │
│                                                                 │
│  Options: Qwen (fast) | DeepSeek (reasoning) | Hybrid          │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Score Fusion                                 │
│                                                                 │
│  final_score = 0.3 * embedding_score + 0.7 * reranker_score    │
│                                                                 │
│                    Return Top 5-10                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
text2image_search/
├── configs/                    # Configuration files
│   └── config.py
├── data/
│   ├── images/                 # Source images (772K+)
│   ├── index/
│   │   ├── faiss.index         # FAISS vector index (~577MB)
│   │   ├── faiss.meta          # Index metadata
│   │   └── shards/             # Incremental shard storage
│   ├── metadata.db             # SQLite metadata (OCR, tags, etc.)
│   └── labeled/                # Labeled data for training
├── logs/                       # Log files (NEW)
│   └── build_index_YYYYMMDD_HHMMSS.log
├── models/
│   ├── Qwen3-VL-Embedding-2B/  # Embedding model
│   ├── Qwen3-VL-Reranker-2B/   # Reranker model
│   └── DeepSeek-R1-Distill-Qwen-7B/  # Optional LLM reranker
├── scripts/
│   ├── build_index.py          # Build vector index
│   ├── benchmark_index.py      # Benchmark performance
│   └── test_system.py          # System tests
├── src/
│   ├── qwen3_vl_embedding.py   # Embedding encoder
│   ├── clip_encoder.py         # CLIP encoder wrapper
│   ├── vector_index.py         # FAISS index management
│   ├── reranker.py             # Reranker (Qwen/DeepSeek/Hybrid)
│   ├── two_stage_search.py     # Two-stage search engine
│   ├── metadata_db.py          # SQLite metadata store
│   ├── image_search.py         # Legacy search engine
│   └── finetune/               # Finetuning modules
│       ├── embedding/
│       │   ├── contrastive_finetune.py
│       │   ├── triplet_finetune.py
│       │   └── hard_negative_finetune.py
│       └── reranker/
│           ├── pointwise_finetune.py
│           ├── pairwise_finetune.py
│           └── listwise_finetune.py
├── server.py                   # API server
└── requirements.txt
```

---

## Models

| Component | Model | Parameters | Embedding Dim | Purpose |
|-----------|-------|------------|---------------|---------|
| Embedding | Qwen3-VL-Embedding-2B | 2B | 2048 | Fast vector recall |
| Reranker | Qwen3-VL-Reranker-2B | 2B | - | Fine-grained scoring |
| Reranker (Alt) | DeepSeek-R1-Distill-Qwen-7B | 7B | - | Reasoning + explanation |

---

## Quick Start

### 1. Build Index (Resume Supported)

```bash
cd /home/zzh/text2image_search

# Basic command
python scripts/build_index.py --no-ocr --batch-size 128 --num-workers 16

# With logging
python scripts/build_index.py --no-ocr --batch-size 128 --num-workers 16 \
    2>&1 | tee logs/build_index_$(date +%Y%m%d_%H%M%S).log
```

**Parameters:**
| Flag | Default | Description |
|------|---------|-------------|
| `--image-dir` | `data/images` | Image directory |
| `--batch-size` | 128 | GPU batch size |
| `--num-workers` | 16 | CPU parallel threads |
| `--no-ocr` | false | Skip OCR extraction |
| `--no-resume` | false | Disable checkpoint resume |
| `--save-every` | 5 | Save checkpoint every N batches |

### 2. Two-Stage Search

```bash
# Text-to-image search
python src/two_stage_search.py --search "cute cat" --recall-k 50 --rerank-k 10

# With different reranker
python src/two_stage_search.py --search "blue sky" --reranker deepseek

# Without reranker (embedding only)
python src/two_stage_search.py --search "food" --no-reranker
```

### 3. API Server

```bash
python server.py
```

---

## Configuration

### TwoStageConfig

```python
@dataclass
class TwoStageConfig:
    # Stage 1: Recall
    recall_top_k: int = 10        # Candidates to recall

    # Stage 2: Rerank
    rerank_top_k: int = 10        # Final results
    use_reranker: bool = True
    reranker_type: str = "qwen"   # "qwen" | "deepseek" | "hybrid"

    # Hybrid weights
    qwen_weight: float = 0.7
    deepseek_weight: float = 0.3

    # Score fusion
    embedding_weight: float = 0.3
    reranker_weight: float = 0.7
```

---

## Finetuning

### Embedding Finetuning

| Method | File | Description |
|--------|------|-------------|
| Contrastive | `contrastive_finetune.py` | InfoNCE loss, batch negatives |
| Triplet | `triplet_finetune.py` | Anchor-positive-negative |
| Hard Negative | `hard_negative_finetune.py` | Hard negative mining |

### Reranker Finetuning

| Method | File | Description |
|--------|------|-------------|
| Pointwise | `pointwise_finetune.py` | Binary relevance |
| Pairwise | `pairwise_finetune.py` | Pairwise comparison |
| Listwise | `listwise_finetune.py` | ListMLE / ListNet |

---

## Output Files

After `build_index.py` completes:

| File | Location | Description |
|------|----------|-------------|
| FAISS Index | `data/index/faiss.index` | Vector index (~577MB) |
| Index Metadata | `data/index/faiss.meta` | Path mappings |
| Shards | `data/index/shards/` | Incremental checkpoints |
| Metadata DB | `data/metadata.db` | SQLite (OCR, tags) |

---

## Performance

| Metric | Value |
|--------|-------|
| Total Images | 772,016 |
| Index Size | ~577 MB |
| Embedding Speed | ~17s / 128 images (GPU) |
| Stage 1 Latency | < 50ms |
| Stage 2 Latency | ~100-500ms (depends on candidates) |
| Top-2 Accuracy | 91% (after optimization) |

---

## Logging

All logs are stored in `/home/zzh/text2image_search/logs/`:

```
logs/
├── build_index_20260206_181200.log
├── build_index_20260206_191900.log
└── ...
```

Naming convention: `{task_name}_{YYYYMMDD_HHMMSS}.log`
