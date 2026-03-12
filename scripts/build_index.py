"""
构建图片向量索引

扫描 data/images/ 目录，将所有图片编码为向量并存储到 FAISS 索引中。
支持断点续传、分片存储、分批构建索引。
"""
import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.image_search import ImageSearchEngine


def main():
    parser = argparse.ArgumentParser(description="构建图片向量索引")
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
        "--num-workers", type=int, default=16,
        help="CPU 并行线程数 (默认: 16)"
    )
    parser.add_argument(
        "--save-every", type=int, default=5,
        help="每 N 个 batch 保存一次断点 (默认: 5)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    image_dir = args.image_dir or str(project_root / "data" / "images")

    print("=" * 60)
    print(" 构建图片向量索引")
    print("=" * 60)
    print(f"图片目录: {image_dir}")
    print(f"batch_size: {args.batch_size}")
    print(f"num_workers: {args.num_workers}")
    print(f"断点续传: {'关闭' if args.no_resume else '开启'}")

    engine = ImageSearchEngine()

    start = time.time()
    engine.index_images(
        image_dir=image_dir,
        batch_size=args.batch_size,
        extract_ocr=not args.no_ocr,
        num_workers=args.num_workers,
        resume=not args.no_resume,
        save_every=args.save_every,
    )
    elapsed = time.time() - start

    print(f"\n总耗时: {elapsed:.1f}s")
    print(f"平均速度: {engine.vector_index.n_vectors / elapsed:.1f} 张/s")


if __name__ == "__main__":
    main()
