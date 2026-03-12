#!/usr/bin/env python
"""
向量索引性能基准测试

测试不同规模数据下各索引类型的性能
"""
import sys
from pathlib import Path
import numpy as np
import time

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.vector_index import VectorIndex


def benchmark_index(
    n_vectors: int,
    dimension: int = 4096,
    index_type: str = None,
    n_queries: int = 100,
    top_k: int = 20
):
    """
    基准测试单个索引配置

    Args:
        n_vectors: 向量数量
        dimension: 向量维度
        index_type: 索引类型
        n_queries: 查询数量
        top_k: 返回数量
    """
    print(f"\n{'='*60}")
    print(f" 测试: {n_vectors:,} 向量, 索引类型: {index_type or 'auto'}")
    print(f"{'='*60}")

    # 生成随机数据
    print(f"生成 {n_vectors:,} 个 {dimension} 维向量...")
    np.random.seed(42)
    embeddings = np.random.randn(n_vectors, dimension).astype(np.float32)
    # L2 归一化
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    paths = [f"image_{i}.jpg" for i in range(n_vectors)]

    # 创建索引
    index = VectorIndex(dimension=dimension)

    # 构建索引
    print("构建索引...")
    start = time.time()
    index.build(embeddings, paths, index_type=index_type)
    build_time = time.time() - start
    print(f"构建耗时: {build_time:.2f}s")

    # 内存估算
    import sys
    index_size_mb = sys.getsizeof(index.index) / 1024 / 1024
    # Faiss 索引实际占用更大，这里简单估算
    estimated_size_mb = n_vectors * dimension * 4 / 1024 / 1024  # float32
    print(f"估算内存: ~{estimated_size_mb:.0f} MB (原始向量)")

    # 搜索测试
    print(f"\n搜索测试: {n_queries} 次查询, Top-{top_k}")
    query_vectors = embeddings[:n_queries]

    # 预热
    _ = index.search(query_vectors[:10], top_k=top_k)

    # 正式测试
    latencies = []
    for i in range(3):  # 3轮取平均
        start = time.time()
        result = index.search(query_vectors, top_k=top_k)
        latency = (time.time() - start) * 1000  # ms
        latencies.append(latency)

    avg_latency = np.mean(latencies)
    qps = n_queries / (avg_latency / 1000)

    print(f"平均延迟: {avg_latency:.1f}ms ({n_queries} 次)")
    print(f"QPS: {qps:.0f}")
    print(f"单次查询延迟: {avg_latency/n_queries:.2f}ms")

    # 召回率测试 (自检索)
    self_search = index.search(embeddings[:100], top_k=1)
    recall_at_1 = np.mean(self_search.indices[:, 0] == np.arange(100))
    print(f"Recall@1 (自检索): {recall_at_1:.2%}")

    return {
        'n_vectors': n_vectors,
        'index_type': index_type,
        'build_time': build_time,
        'avg_latency_ms': avg_latency,
        'qps': qps,
        'recall_at_1': recall_at_1,
    }


def run_full_benchmark():
    """运行完整基准测试"""
    print("=" * 70)
    print(" 向量索引性能基准测试")
    print("=" * 70)
    print(f"维度: 4096 (Qwen3-VL-Embedding)")

    results = []

    # 不同规模测试
    test_configs = [
        # (n_vectors, index_type)
        (1_000, "Flat"),
        (10_000, "Flat"),
        (10_000, "IVF"),
        (100_000, "IVF"),
        (100_000, "HNSW"),
        # 以下需要更多内存，按需启用
        # (1_000_000, "IVF"),
        # (1_000_000, "HNSW"),
        # (10_000_000, "IVF_PQ"),
    ]

    for n_vectors, index_type in test_configs:
        try:
            result = benchmark_index(
                n_vectors=n_vectors,
                index_type=index_type,
                n_queries=100,
                top_k=20
            )
            results.append(result)
        except Exception as e:
            print(f"测试失败: {e}")

    # 打印总结
    print("\n" + "=" * 70)
    print(" 测试总结")
    print("=" * 70)
    print(f"{'数据量':<15} {'索引类型':<10} {'构建(s)':<10} {'延迟(ms)':<12} {'QPS':<10} {'Recall@1':<10}")
    print("-" * 70)

    for r in results:
        print(f"{r['n_vectors']:,<15} {r['index_type']:<10} {r['build_time']:<10.2f} {r['avg_latency_ms']:<12.1f} {r['qps']:<10.0f} {r['recall_at_1']:<10.2%}")

    # 千万级数据建议
    print("\n" + "=" * 70)
    print(" 千万级数据建议")
    print("=" * 70)
    print("""
    数据量          推荐索引     内存需求          备注
    ─────────────────────────────────────────────────────────
    < 50万          Flat        ~8GB (4096维)     精确搜索
    50万 - 500万    IVF         ~20GB             需要训练
    500万 - 5000万  HNSW        ~40-80GB          高召回率，推荐
    > 5000万        IVF_PQ      ~20-40GB          压缩存储，省内存

    你的配置 (120GB GPU):
    - 可以用 HNSW 处理 ~3000万 图片
    - 或用 IVF_PQ 处理 ~1亿 图片
    """)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors", type=int, default=10000, help="向量数量")
    parser.add_argument("--index", type=str, default=None, help="索引类型")
    parser.add_argument("--full", action="store_true", help="运行完整基准测试")

    args = parser.parse_args()

    if args.full:
        run_full_benchmark()
    else:
        benchmark_index(
            n_vectors=args.vectors,
            index_type=args.index
        )
