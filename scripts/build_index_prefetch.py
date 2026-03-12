"""
构建图片向量索引 (预加载优化版)

使用 CPU 预加载 + GPU 并行流水线，提升 10-20% 速度
"""
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.image_search import ImageSearchEngine
from src.prefetch_dataloader import PrefetchDataLoader
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Optional
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="构建图片向量索引 (预加载优化版)")
    parser.add_argument(
        "--image-dir", type=str, default=None,
        help="图片目录 (默认: data/images)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=128,
        help="批处理大小 (默认: 128)"
    )
    parser.add_argument(
        "--no-ocr", action="store_true",
        help="跳过 OCR 提取 (加快速度)"
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="不使用断点续传，从头开始"
    )
    parser.add_argument(
        "--num-workers", type=int, default=8,
        help="CPU 预加载线程数 (默认: 8)"
    )
    parser.add_argument(
        "--prefetch", type=int, default=3,
        help="预加载 batch 数量 (默认: 3)"
    )
    parser.add_argument(
        "--save-every", type=int, default=5,
        help="每 N 个 batch 保存一次断点 (默认: 5)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    image_dir = args.image_dir or str(project_root / "data" / "images")

    print("=" * 60)
    print(" 构建图片向量索引 (预加载优化版)")
    print("=" * 60)
    print(f"图片目录: {image_dir}")
    print(f"batch_size: {args.batch_size}")
    print(f"num_workers: {args.num_workers}")
    print(f"prefetch: {args.prefetch} batches")
    print(f"断点续传: {'关闭' if args.no_resume else '开启'}")

    # 初始化引擎
    engine = ImageSearchEngine()
    engine.initialize(load_index=False, load_ocr=not args.no_ocr)

    # 设置 shard 目录
    shard_dir = engine.cfg.index.index_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    progress_path = shard_dir / "progress.json"

    # 扫描图片
    print(f"\n扫描图片目录: {image_dir}")
    image_dir = Path(image_dir)
    extensions = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
    image_paths = []
    for ext in extensions:
        image_paths.extend(image_dir.glob(f"**/*{ext}"))
        image_paths.extend(image_dir.glob(f"**/*{ext.upper()}"))
    image_paths = sorted(set(str(p) for p in image_paths))
    print(f"找到 {len(image_paths)} 张图片")

    if not image_paths:
        print("没有找到图片，退出")
        return

    # 断点续传
    processed_set, shard_count, total_processed = set(), 0, 0
    if not args.no_resume:
        processed_set, shard_count, total_processed = engine._load_progress(shard_dir)
        if processed_set:
            print(f"断点续传: 已处理 {total_processed} 张, {shard_count} 个 shard")

    remaining_paths = [p for p in image_paths if p not in processed_set]
    print(f"本次需处理: {len(remaining_paths)} 张 (跳过 {len(image_paths) - len(remaining_paths)} 张)")

    if not remaining_paths:
        print("所有图片已处理，直接构建索引")
    else:
        total_images = len(remaining_paths)
        total_batches = (total_images + args.batch_size - 1) // args.batch_size
        index_start_time = time.time()

        # 开启批量插入模式
        engine.metadata_db.begin_bulk_insert()
        print("已开启批量插入模式 (FTS5 触发器暂停)")

        ocr_enabled = not args.no_ocr and engine.ocr_extractor is not None
        print(f"流水线并行: CPU {args.num_workers} 线程预加载 + GPU 编码")
        print(f"预加载队列: {args.prefetch} batches")
        print(f"shard 目录: {shard_dir}")

        # 创建预加载 DataLoader
        dataloader = PrefetchDataLoader(
            image_paths=remaining_paths,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_count=args.prefetch,
            instruction="表示这张图片的内容。"
        )

        cpu_pool = ThreadPoolExecutor(max_workers=args.num_workers)
        prev_cpu_future: Optional[Future] = None
        pipeline_executor = ThreadPoolExecutor(max_workers=1)

        from tqdm import tqdm

        try:
            pbar = tqdm(dataloader, desc="处理图片", total=total_batches)

            for batch in pbar:
                batch_start = time.time()
                batch_num = batch["batch_idx"] + 1
                inputs = batch["inputs"]
                valid_paths = batch["paths"]
                load_time = batch["load_time"]

                if not inputs:
                    continue

                # ===== GPU: 编码 (图片已经预加载到内存) =====
                encode_start = time.time()
                try:
                    embeddings = engine.clip_encoder.model.process(inputs)
                    embeddings = embeddings.detach().cpu().numpy()
                except Exception as e:
                    print(f"\nBatch {batch_num} 编码失败: {e}")
                    continue
                encode_time = time.time() - encode_start

                # ===== 写 shard =====
                if len(valid_paths) > 0:
                    engine._save_shard(shard_dir, shard_count, embeddings, valid_paths)
                    shard_count += 1

                # ===== 等待上一批 CPU 工作 =====
                if prev_cpu_future is not None:
                    prev_cpu_future.result()

                # ===== CPU: 元数据/写库 =====
                prev_cpu_future = pipeline_executor.submit(
                    engine._process_cpu_batch, valid_paths, ocr_enabled, cpu_pool
                )

                # 更新已处理集合
                processed_set.update(valid_paths)
                total_processed += len(valid_paths)

                # 定期保存断点
                if batch_num % args.save_every == 0:
                    engine._save_progress(progress_path, shard_count, total_processed)

                batch_time = time.time() - batch_start
                elapsed_total = time.time() - index_start_time
                speed = total_processed / elapsed_total if elapsed_total > 0 else 0
                eta = (len(remaining_paths) - total_processed) / speed if speed > 0 else 0

                # 更新进度条
                pbar.set_postfix({
                    'load': f'{load_time:.1f}s',
                    'gpu': f'{encode_time:.1f}s',
                    'speed': f'{speed:.1f}/s',
                    'eta': f'{eta/3600:.1f}h'
                })

                # 清理图片内存
                for img in batch.get("images", []):
                    if hasattr(img, 'close'):
                        try:
                            img.close()
                        except:
                            pass

        except KeyboardInterrupt:
            print("\n\n中断! 保存断点...")
            engine._save_progress(progress_path, shard_count, total_processed)
            raise

        finally:
            dataloader.stop()

            # 等最后一批 CPU
            if prev_cpu_future is not None:
                prev_cpu_future.result()

            pipeline_executor.shutdown(wait=True)
            cpu_pool.shutdown(wait=True)

        # 保存最终进度
        engine._save_progress(progress_path, shard_count, total_processed)

        # 结束批量插入
        fts_start = time.time()
        engine.metadata_db.end_bulk_insert()
        print(f"FTS5 索引重建耗时: {time.time() - fts_start:.1f}s")

        elapsed = time.time() - index_start_time
        print(f"\n编码阶段完成! {total_processed} 张, 耗时 {elapsed:.1f}s, "
              f"速度 {len(remaining_paths) / elapsed:.1f} 张/s")

    # 从 shard 构建 FAISS 索引
    print(f"\n从 {shard_count} 个 shard 构建 FAISS 索引...")
    build_start = time.time()
    engine.vector_index.build_from_shards(str(shard_dir))
    engine.vector_index.save()
    print(f"索引构建耗时: {time.time() - build_start:.1f}s")

    print(f"\n全部完成!")
    print(f"  图片数: {engine.vector_index.n_vectors:,}")
    print(f"  数据库记录: {engine.metadata_db.count()}")


if __name__ == "__main__":
    main()
