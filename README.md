# Text2ImageSearch - 自然语言图片检索系统

通过自然语言描述搜索图片。输入文本查询（如"一只在草地上奔跑的狗"），返回语义最匹配的图片。

## 系统架构

```
用户查询（自然语言）
       │
       ▼
┌──────────────┐     ┌──────────────┐
│  文本编码器   │     │  图片编码器   │  ← Qwen3-VL-Embedding-8B
│  text → vec  │     │  image → vec │
└──────┬───────┘     └──────┬───────┘
       │                    │
       ▼                    ▼
┌──────────────────────────────────┐
│         FAISS 向量索引            │  ← 余弦相似度检索
│     (69K 图片的 4096 维向量)      │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│      Reranker 精排（可选）        │  ← Qwen3-VL-Reranker-8B
│    对 Top-50 候选重新打分排序      │
└──────────────┬───────────────────┘
               │
               ▼
          返回 Top-K 图片
```

## 项目结构

```
text2imagesearch/
├── configs/
│   └── config.py                # 系统配置
├── src/
│   ├── clip_encoder.py          # 图片/文本 → 4096维向量
│   ├── qwen3_vl_embedding.py    # Qwen3-VL 模型封装
│   ├── vector_index.py          # FAISS 索引（支持 Flat/IVF/HNSW/IVF_PQ）
│   ├── metadata_db.py           # SQLite 元数据 + FTS5 全文检索
│   ├── image_search.py          # 搜索引擎（CLIP + OCR 混合检索）
│   ├── two_stage_search.py      # 两阶段搜索（召回 + 精排）
│   ├── reranker.py              # 精排模型（Qwen / DeepSeek / 混合）
│   ├── image_classifier.py      # 零样本图片分类
│   └── ocr_extractor.py         # PaddleOCR 文字提取
├── scripts/
│   ├── build_index.py           # 构建向量索引
│   ├── test_system.py           # 系统测试
│   └── benchmark_index.py       # 性能基准测试
├── data/
│   ├── images/                  # 图片库（69,392 张）
│   └── index/                   # FAISS 索引存储
├── models/                      # 本地模型
│   ├── Qwen3-VL-Embedding-8B/   # 编码模型
│   ├── Qwen3-VL-Reranker-8B/    # 精排模型
│   └── DeepSeek-R1-Distill-Qwen-7B/  # LLM 精排（可选）
└── requirements.txt
```

## 检索流程

### 单阶段检索（适合 < 5 万图片）

1. 用 Qwen3-VL-Embedding 将查询文本编码为 4096 维向量
2. 在 FAISS 索引中搜索最近邻，返回 Top-K
3. 可选：结合 OCR 全文检索分数（权重 CLIP 0.7 + OCR 0.3）

### 两阶段检索（适合 5 万 - 100 万图片）

1. **召回阶段**：FAISS 向量检索，取 Top-50 候选（~10ms）
2. **精排阶段**：Reranker 对候选逐一打分，取 Top-10（~100ms）
3. 分数融合：`0.3 × 召回分 + 0.7 × 精排分`

## 使用方法

### 1. 构建索引

将 `data/images/` 中所有图片编码为向量并存储：

```bash
python scripts/build_index.py --no-ocr
```

参数：
- `--image-dir PATH`：指定图片目录（默认 `data/images/`）
- `--batch-size N`：批处理大小（默认 100）
- `--no-ocr`：跳过 OCR 提取（自然图像建议跳过）

索引产出：
- `data/index/faiss.index` — FAISS 向量索引
- `data/index/faiss.meta` — 路径映射元数据
- `data/metadata.db` — SQLite 图片元数据

### 2. 搜索

```python
from src.image_search import ImageSearchEngine

engine = ImageSearchEngine()
engine.initialize()

# 文本搜索图片
response = engine.search("一只在草地上奔跑的狗", top_k=10)
for r in response.results:
    print(f"{r.filename}: {r.combined_score:.4f}")

# 以图搜图
response = engine.search_by_image("query.jpg", top_k=10)
```

命令行方式：

```bash
python src/image_search.py --search "蓝天白云下的山"
```

### 3. 两阶段搜索（更高精度）

```python
from src.two_stage_search import TwoStageImageSearch, TwoStageConfig

cfg = TwoStageConfig(recall_top_k=50, rerank_top_k=10, reranker_type="qwen")
engine = TwoStageImageSearch(search_cfg=cfg)
engine.initialize()

response = engine.search("白色的汽车")
```

## FAISS 索引类型自动选择

| 数据量 | 索引类型 | 特点 |
|--------|----------|------|
| < 5 万 | Flat | 精确搜索，无损 |
| 5 万 - 100 万 | IVF | 倒排索引，速度快 |
| 100 万 - 5000 万 | HNSW | 图索引，高召回 |
| > 5000 万 | IVF_PQ | 压缩索引，省内存 |

## 验收指标

- 准确率：> 80%（Top-K 命中率）
- 性能：> 10 张/s（索引构建速度）

## 依赖安装

```bash
pip install -r requirements.txt
```

核心依赖：torch, transformers, faiss-cpu (或 faiss-gpu), Pillow, tqdm
