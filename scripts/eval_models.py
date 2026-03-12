#!/usr/bin/env python
"""
多模型评估框架

评估指标:
- Recall@K: 召回率 (top-K 中是否包含正确答案)
- MRR: Mean Reciprocal Rank (正确答案排名的倒数平均)
- NDCG@K: Normalized Discounted Cumulative Gain
- Top-1/5/10 Accuracy: 准确率

支持的模型:
1. Qwen3-VL-Embedding-2B (默认)
2. Qwen3-VL-Embedding-8B
3. CLIP (OpenAI)
4. Qwen3-VL-Reranker (两阶段)

用法:
    python scripts/eval_models.py --model qwen-2b --dataset labeled
    python scripts/eval_models.py --model all --dataset labeled
"""

import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class EvalConfig:
    """评估配置"""
    # 数据集
    dataset_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "labeled")

    # 评估参数
    top_k_values: List[int] = field(default_factory=lambda: [1, 5, 10, 20])

    # 模型配置
    model_type: str = "qwen-2b"  # qwen-2b, qwen-8b, clip, two-stage
    use_reranker: bool = False
    reranker_type: str = "qwen"  # qwen, deepseek

    # 输出
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "eval_results")


@dataclass
class QueryResult:
    """单个查询的评估结果"""
    query_id: str
    query_text: str
    ground_truth: List[str]  # 正确答案路径列表
    predictions: List[str]   # 预测结果路径列表
    scores: List[float]      # 预测分数
    latency_ms: float

    # 计算的指标
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    reciprocal_rank: float = 0.0
    first_hit_rank: int = -1  # -1 表示没有命中


@dataclass
class EvalMetrics:
    """评估指标汇总"""
    model_name: str
    dataset_name: str
    n_queries: int

    # 主要指标
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0  # Mean Reciprocal Rank
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)

    # 准确率
    top1_accuracy: float = 0.0
    top5_accuracy: float = 0.0
    top10_accuracy: float = 0.0

    # 延迟
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0

    # 详细结果
    per_query_results: List[Dict] = field(default_factory=list)


def load_labeled_dataset(dataset_dir: Path) -> List[Dict]:
    """
    加载标注数据集

    数据格式 (labeled/queries.json):
    [
        {
            "query_id": "q001",
            "query": "白色的汽车",
            "relevant_images": ["car_001.jpg", "car_002.jpg"],
            "category": "vehicle"
        },
        ...
    ]
    """
    queries_file = dataset_dir / "queries.json"

    if queries_file.exists():
        with open(queries_file) as f:
            return json.load(f)

    # 如果没有标注文件，从目录结构推断
    # 假设目录结构: labeled/{category}/{image}.jpg
    print(f"未找到 queries.json，从目录结构生成测试数据...")

    queries = []
    categories = [d for d in dataset_dir.iterdir() if d.is_dir()]

    for cat_dir in categories:
        category = cat_dir.name
        images = list(cat_dir.glob("*.jpg")) + list(cat_dir.glob("*.png"))

        if images:
            # 为每个类别创建一个查询
            queries.append({
                "query_id": f"q_{category}",
                "query": category.replace("_", " "),
                "relevant_images": [str(img) for img in images],
                "category": category
            })

    return queries


def create_synthetic_dataset(image_dir: Path, n_queries: int = 50) -> List[Dict]:
    """
    从图片目录创建合成评估数据集

    策略: 使用图片文件名作为查询
    """
    images = list(image_dir.glob("**/*.jpg")) + list(image_dir.glob("**/*.png"))

    if len(images) < n_queries:
        n_queries = len(images)

    # 随机采样
    np.random.seed(42)
    selected = np.random.choice(len(images), n_queries, replace=False)

    queries = []
    for i, idx in enumerate(selected):
        img_path = images[idx]
        # 从文件名提取查询
        query_text = img_path.stem.replace("_", " ").replace("-", " ")

        queries.append({
            "query_id": f"synthetic_{i:04d}",
            "query": query_text,
            "relevant_images": [str(img_path)],
            "category": img_path.parent.name
        })

    return queries


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, config: EvalConfig):
        self.config = config
        self.model = None
        self.index = None

    def load_model(self, model_type: str):
        """加载指定模型"""
        print(f"\n加载模型: {model_type}")

        if model_type == "qwen-2b":
            from src.clip_encoder import CLIPEncoder
            from configs.config import CLIPConfig

            cfg = CLIPConfig(
                model_name=str(PROJECT_ROOT / "models" / "Qwen3-VL-Embedding-2B"),
                embedding_dim=4096
            )
            self.model = CLIPEncoder(cfg)
            self.model_name = "Qwen3-VL-Embedding-2B"

        elif model_type == "qwen-8b":
            from src.clip_encoder import CLIPEncoder
            from configs.config import CLIPConfig

            cfg = CLIPConfig(
                model_name=str(PROJECT_ROOT / "models" / "Qwen3-VL-Embedding-8B"),
                embedding_dim=4096,
                batch_size=32  # 8B 模型需要更小的 batch
            )
            self.model = CLIPEncoder(cfg)
            self.model_name = "Qwen3-VL-Embedding-8B"

        elif model_type == "two-stage":
            from src.two_stage_search import TwoStageImageSearch, TwoStageConfig

            search_cfg = TwoStageConfig(
                recall_top_k=50,
                rerank_top_k=20,
                use_reranker=True,
                reranker_type=self.config.reranker_type
            )
            self.model = TwoStageImageSearch(search_cfg=search_cfg)
            self.model.initialize(load_index=True)
            self.model_name = f"TwoStage-{self.config.reranker_type}"

        else:
            raise ValueError(f"未知模型类型: {model_type}")

        print(f"模型加载完成: {self.model_name}")

    def load_index(self):
        """加载向量索引"""
        if hasattr(self.model, 'vector_index'):
            # two-stage 模型已经加载了索引
            return

        from src.vector_index import VectorIndex
        from configs.config import config

        self.index = VectorIndex(
            config.index,
            dimension=self.model.cfg.embedding_dim
        )

        index_path = config.index.index_dir / "faiss.index"
        if index_path.exists():
            self.index.load(index_path)
            print(f"索引加载完成: {self.index.n_vectors} 个向量")
        else:
            raise FileNotFoundError(f"索引文件不存在: {index_path}")

    def search(self, query: str, top_k: int = 20) -> Tuple[List[str], List[float], float]:
        """
        执行搜索

        Returns:
            (paths, scores, latency_ms)
        """
        start_time = time.time()

        if hasattr(self.model, 'search'):
            # TwoStageImageSearch
            response = self.model.search(query, rerank_top_k=top_k)
            paths = [r.path for r in response.results]
            scores = [r.final_score for r in response.results]
            latency_ms = response.total_latency_ms
        else:
            # CLIPEncoder + VectorIndex
            query_embedding = self.model.encode_text(query)
            result = self.index.search(query_embedding, top_k=top_k)
            paths = self.index.get_paths(result.indices)[0]
            scores = result.scores[0].tolist()
            latency_ms = (time.time() - start_time) * 1000

        return paths, scores, latency_ms

    def evaluate_query(self, query_data: Dict, max_k: int = 20) -> QueryResult:
        """评估单个查询"""
        query_id = query_data["query_id"]
        query_text = query_data["query"]
        ground_truth = query_data["relevant_images"]

        # 执行搜索
        paths, scores, latency_ms = self.search(query_text, top_k=max_k)

        # 标准化路径用于比较
        gt_set = set(Path(p).name for p in ground_truth)
        pred_names = [Path(p).name for p in paths]

        # 计算 Recall@K
        recall_at_k = {}
        for k in self.config.top_k_values:
            top_k_preds = set(pred_names[:k])
            hits = len(gt_set & top_k_preds)
            recall_at_k[k] = hits / len(gt_set) if gt_set else 0.0

        # 计算 Reciprocal Rank
        first_hit_rank = -1
        for i, pred_name in enumerate(pred_names):
            if pred_name in gt_set:
                first_hit_rank = i + 1
                break

        reciprocal_rank = 1.0 / first_hit_rank if first_hit_rank > 0 else 0.0

        return QueryResult(
            query_id=query_id,
            query_text=query_text,
            ground_truth=ground_truth,
            predictions=paths,
            scores=scores,
            latency_ms=latency_ms,
            recall_at_k=recall_at_k,
            reciprocal_rank=reciprocal_rank,
            first_hit_rank=first_hit_rank
        )

    def evaluate_dataset(self, queries: List[Dict]) -> EvalMetrics:
        """评估整个数据集"""
        print(f"\n开始评估: {len(queries)} 个查询")

        results = []
        latencies = []

        for i, query_data in enumerate(queries):
            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{len(queries)}")

            result = self.evaluate_query(query_data)
            results.append(result)
            latencies.append(result.latency_ms)

        # 汇总指标
        n_queries = len(results)

        # Recall@K
        recall_at_k = {}
        for k in self.config.top_k_values:
            recall_at_k[k] = np.mean([r.recall_at_k.get(k, 0) for r in results])

        # MRR
        mrr = np.mean([r.reciprocal_rank for r in results])

        # 准确率 (至少有一个命中)
        top1_acc = np.mean([1 if r.first_hit_rank == 1 else 0 for r in results])
        top5_acc = np.mean([1 if 0 < r.first_hit_rank <= 5 else 0 for r in results])
        top10_acc = np.mean([1 if 0 < r.first_hit_rank <= 10 else 0 for r in results])

        # NDCG@K
        ndcg_at_k = {}
        for k in self.config.top_k_values:
            ndcg_scores = []
            for r in results:
                dcg = self._compute_dcg(r, k)
                idcg = self._compute_idcg(r, k)
                ndcg = dcg / idcg if idcg > 0 else 0.0
                ndcg_scores.append(ndcg)
            ndcg_at_k[k] = np.mean(ndcg_scores)

        # 延迟统计
        latencies = np.array(latencies)

        return EvalMetrics(
            model_name=self.model_name,
            dataset_name=str(self.config.dataset_dir.name),
            n_queries=n_queries,
            recall_at_k=recall_at_k,
            mrr=mrr,
            ndcg_at_k=ndcg_at_k,
            top1_accuracy=top1_acc,
            top5_accuracy=top5_acc,
            top10_accuracy=top10_acc,
            avg_latency_ms=float(np.mean(latencies)),
            p50_latency_ms=float(np.percentile(latencies, 50)),
            p99_latency_ms=float(np.percentile(latencies, 99)),
            per_query_results=[asdict(r) for r in results[:10]]  # 保存前10个详细结果
        )

    def _compute_dcg(self, result: QueryResult, k: int) -> float:
        """计算 DCG@K"""
        gt_set = set(Path(p).name for p in result.ground_truth)

        dcg = 0.0
        for i, pred in enumerate(result.predictions[:k]):
            pred_name = Path(pred).name
            rel = 1.0 if pred_name in gt_set else 0.0
            dcg += rel / np.log2(i + 2)  # log2(rank+1), rank从1开始

        return dcg

    def _compute_idcg(self, result: QueryResult, k: int) -> float:
        """计算 IDCG@K (理想 DCG)"""
        n_relevant = len(result.ground_truth)
        n_relevant = min(n_relevant, k)

        idcg = 0.0
        for i in range(n_relevant):
            idcg += 1.0 / np.log2(i + 2)

        return idcg


def print_metrics(metrics: EvalMetrics):
    """打印评估结果"""
    print("\n" + "=" * 70)
    print(f" 评估结果: {metrics.model_name}")
    print("=" * 70)

    print(f"\n数据集: {metrics.dataset_name}")
    print(f"查询数: {metrics.n_queries}")

    print("\n--- 召回率 (Recall@K) ---")
    for k, v in sorted(metrics.recall_at_k.items()):
        print(f"  Recall@{k}: {v:.4f} ({v*100:.1f}%)")

    print("\n--- 准确率 ---")
    print(f"  Top-1 Accuracy: {metrics.top1_accuracy:.4f} ({metrics.top1_accuracy*100:.1f}%)")
    print(f"  Top-5 Accuracy: {metrics.top5_accuracy:.4f} ({metrics.top5_accuracy*100:.1f}%)")
    print(f"  Top-10 Accuracy: {metrics.top10_accuracy:.4f} ({metrics.top10_accuracy*100:.1f}%)")

    print("\n--- 排序质量 ---")
    print(f"  MRR: {metrics.mrr:.4f}")
    for k, v in sorted(metrics.ndcg_at_k.items()):
        print(f"  NDCG@{k}: {v:.4f}")

    print("\n--- 延迟 ---")
    print(f"  平均: {metrics.avg_latency_ms:.1f}ms")
    print(f"  P50: {metrics.p50_latency_ms:.1f}ms")
    print(f"  P99: {metrics.p99_latency_ms:.1f}ms")


def save_metrics(metrics: EvalMetrics, output_dir: Path):
    """保存评估结果"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存完整结果
    output_file = output_dir / f"eval_{metrics.model_name}_{int(time.time())}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(asdict(metrics), f, indent=2, ensure_ascii=False, default=str)

    print(f"\n结果已保存: {output_file}")

    # 保存汇总到 CSV
    summary_file = output_dir / "eval_summary.csv"
    header = "model,dataset,n_queries,recall@1,recall@5,recall@10,mrr,top1_acc,top5_acc,avg_latency_ms\n"

    row = f"{metrics.model_name},{metrics.dataset_name},{metrics.n_queries},"
    row += f"{metrics.recall_at_k.get(1,0):.4f},{metrics.recall_at_k.get(5,0):.4f},{metrics.recall_at_k.get(10,0):.4f},"
    row += f"{metrics.mrr:.4f},{metrics.top1_accuracy:.4f},{metrics.top5_accuracy:.4f},{metrics.avg_latency_ms:.1f}\n"

    if not summary_file.exists():
        with open(summary_file, "w") as f:
            f.write(header)

    with open(summary_file, "a") as f:
        f.write(row)


def main():
    parser = argparse.ArgumentParser(description="多模型评估框架")
    parser.add_argument("--model", type=str, default="qwen-2b",
                        choices=["qwen-2b", "qwen-8b", "two-stage", "all"],
                        help="要评估的模型")
    parser.add_argument("--dataset", type=str, default="labeled",
                        help="数据集目录名 (在 data/ 下)")
    parser.add_argument("--synthetic", action="store_true",
                        help="使用合成数据集")
    parser.add_argument("--n_queries", type=int, default=50,
                        help="合成数据集的查询数量")
    parser.add_argument("--reranker", type=str, default="qwen",
                        choices=["qwen", "deepseek"],
                        help="two-stage 模式的 reranker 类型")
    parser.add_argument("--output", type=str, default=None,
                        help="输出目录")

    args = parser.parse_args()

    # 配置
    config = EvalConfig(
        dataset_dir=PROJECT_ROOT / "data" / args.dataset,
        reranker_type=args.reranker
    )

    if args.output:
        config.output_dir = Path(args.output)

    # 加载数据集
    if args.synthetic:
        queries = create_synthetic_dataset(
            PROJECT_ROOT / "data" / "images",
            n_queries=args.n_queries
        )
    else:
        queries = load_labeled_dataset(config.dataset_dir)

    if not queries:
        print("未找到评估数据，使用合成数据集...")
        queries = create_synthetic_dataset(
            PROJECT_ROOT / "data" / "images",
            n_queries=args.n_queries
        )

    print(f"加载了 {len(queries)} 个查询")

    # 评估模型
    models_to_eval = ["qwen-2b", "qwen-8b", "two-stage"] if args.model == "all" else [args.model]

    all_metrics = []

    for model_type in models_to_eval:
        try:
            evaluator = ModelEvaluator(config)
            evaluator.load_model(model_type)

            if model_type != "two-stage":
                evaluator.load_index()

            metrics = evaluator.evaluate_dataset(queries)
            all_metrics.append(metrics)

            print_metrics(metrics)
            save_metrics(metrics, config.output_dir)

        except Exception as e:
            print(f"\n模型 {model_type} 评估失败: {e}")
            import traceback
            traceback.print_exc()

    # 打印对比总结
    if len(all_metrics) > 1:
        print("\n" + "=" * 70)
        print(" 模型对比")
        print("=" * 70)
        print(f"{'Model':<30} {'Recall@10':>12} {'MRR':>10} {'Top-5 Acc':>12} {'Latency':>12}")
        print("-" * 70)
        for m in all_metrics:
            print(f"{m.model_name:<30} {m.recall_at_k.get(10,0):>11.1%} {m.mrr:>10.4f} {m.top5_accuracy:>11.1%} {m.avg_latency_ms:>10.1f}ms")


if __name__ == "__main__":
    main()
