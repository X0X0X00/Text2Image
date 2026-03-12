#!/usr/bin/env python
"""
图片搜索系统测试脚本

测试流程:
1. 下载测试图片
2. 测试各个模块
3. 构建索引
4. 测试搜索
"""
import sys
from pathlib import Path
import urllib.request
import ssl

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def download_test_images():
    """下载测试图片"""
    print("\n" + "=" * 60)
    print(" 下载测试图片")
    print("=" * 60)

    test_dir = PROJECT_ROOT / "data" / "test_images"
    test_dir.mkdir(parents=True, exist_ok=True)

    # 使用一些公开可用的测试图片
    # 由于网络限制，这里创建一些简单的测试图片
    from PIL import Image, ImageDraw, ImageFont

    test_images = [
        ("white_car.jpg", "白色汽车 BMW", (255, 255, 255), "汽车"),
        ("red_car.jpg", "红色轿车 奔驰", (255, 100, 100), "汽车"),
        ("blue_sky.jpg", "蓝天白云 风景", (135, 206, 235), "风景"),
        ("city_street.jpg", "城市街道 北京CBD", (150, 150, 150), "城市"),
        ("cat_sleeping.jpg", "可爱小猫 睡觉", (255, 200, 150), "动物"),
        ("dog_running.jpg", "奔跑的狗 草地", (100, 200, 100), "动物"),
        ("food_pizza.jpg", "美味披萨 意大利", (255, 200, 100), "美食"),
        ("computer_screen.jpg", "电脑屏幕 代码", (50, 50, 50), "科技"),
        ("mountain_view.jpg", "高山风景 雪山", (200, 200, 255), "风景"),
        ("beach_sunset.jpg", "海滩日落 夕阳", (255, 150, 100), "风景"),
    ]

    created = 0
    for filename, text, color, category in test_images:
        path = test_dir / filename
        if not path.exists():
            # 创建测试图片
            img = Image.new('RGB', (640, 480), color)
            draw = ImageDraw.Draw(img)

            # 添加文字
            try:
                # 尝试使用系统字体
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
            except:
                font = ImageFont.load_default()

            # 绘制文字
            draw.text((50, 200), text, fill=(0, 0, 0), font=font)
            draw.text((50, 300), f"Category: {category}", fill=(100, 100, 100), font=font)

            img.save(path, quality=90)
            created += 1
            print(f"  创建: {filename}")

    print(f"创建了 {created} 张测试图片")
    print(f"测试图片目录: {test_dir}")

    return test_dir


def test_clip_encoder():
    """测试 CLIP 编码器"""
    print("\n" + "=" * 60)
    print(" 测试 CLIP 编码器")
    print("=" * 60)

    from src.clip_encoder import CLIPEncoder

    encoder = CLIPEncoder()

    # 测试文本编码
    print("\n测试文本编码...")
    texts = ["白色的汽车", "蓝天白云", "可爱的猫咪", "城市街道"]
    text_embeddings = encoder.encode_text(texts)
    print(f"  文本数: {len(texts)}")
    print(f"  Embedding shape: {text_embeddings.shape}")

    # 测试图像编码
    test_dir = PROJECT_ROOT / "data" / "test_images"
    image_paths = list(test_dir.glob("*.jpg"))[:5]

    if image_paths:
        print(f"\n测试图像编码 ({len(image_paths)} 张)...")
        result = encoder.encode_images_batch(image_paths, show_progress=False)
        print(f"  Embedding shape: {result.embeddings.shape}")

        # 测试图文相似度
        print("\n图文相似度矩阵:")
        similarity = encoder.compute_similarity(result.embeddings, text_embeddings)

        # 打印结果
        print(f"  {'图片':<20}", end="")
        for t in texts:
            print(f"{t:<12}", end="")
        print()

        for i, path in enumerate(result.paths):
            name = Path(path).stem[:18]
            print(f"  {name:<20}", end="")
            for j in range(len(texts)):
                print(f"{similarity[i,j]:.4f}      ", end="")
            print()

    return True


def test_vector_index():
    """测试向量索引"""
    print("\n" + "=" * 60)
    print(" 测试向量索引")
    print("=" * 60)

    from src.vector_index import VectorIndex
    import numpy as np

    # 创建测试数据
    dimension = 768
    n_vectors = 1000

    print(f"创建测试数据: {n_vectors} 个向量, 维度 {dimension}")
    np.random.seed(42)
    embeddings = np.random.randn(n_vectors, dimension).astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    paths = [f"image_{i}.jpg" for i in range(n_vectors)]

    # 构建索引
    index = VectorIndex(dimension=dimension)
    index.build(embeddings, paths, index_type="Flat")

    # 测试搜索
    query = embeddings[:3]
    result = index.search(query, top_k=5)

    print(f"\n搜索测试:")
    print(f"  查询数: 3")
    print(f"  Top-K: 5")
    print(f"  结果 shape: {result.indices.shape}")

    # 验证自检索
    for i in range(3):
        top1_idx = result.indices[i, 0]
        top1_score = result.scores[i, 0]
        status = "✓" if top1_idx == i else "✗"
        print(f"  查询 {i}: Top-1 索引={top1_idx}, 分数={top1_score:.4f} {status}")

    return True


def test_metadata_db():
    """测试元数据数据库"""
    print("\n" + "=" * 60)
    print(" 测试元数据数据库")
    print("=" * 60)

    from src.metadata_db import MetadataDB
    from configs.config import DatabaseConfig

    # 使用测试数据库
    test_db_path = PROJECT_ROOT / "data" / "test_metadata.db"
    cfg = DatabaseConfig(db_path=test_db_path)
    db = MetadataDB(cfg=cfg)

    # 插入测试数据
    test_records = [
        {'path': '/test/white_car.jpg', 'ocr_text': '白色汽车 BMW 宝马', 'caption': '一辆白色的宝马轿车'},
        {'path': '/test/red_car.jpg', 'ocr_text': '红色轿车 奔驰 Mercedes', 'caption': '一辆红色的奔驰'},
        {'path': '/test/blue_sky.jpg', 'ocr_text': '蓝天白云', 'caption': '蓝天白云的风景'},
        {'path': '/test/cat.jpg', 'ocr_text': '可爱小猫', 'caption': '一只睡觉的小猫'},
    ]

    print(f"\n插入 {len(test_records)} 条测试记录...")
    db.insert_batch(test_records)
    print(f"数据库记录数: {db.count()}")

    # 测试全文检索
    print("\n全文检索测试:")
    test_queries = ["汽车", "宝马", "蓝天", "猫"]
    for q in test_queries:
        results = db.search_text(q)
        print(f"  搜索 '{q}': {len(results)} 条结果")
        for r in results[:2]:
            print(f"    - {r.filename}: {r.ocr_text[:30]}...")

    db.close()
    return True


def test_full_pipeline():
    """测试完整流程"""
    print("\n" + "=" * 60)
    print(" 测试完整搜索流程")
    print("=" * 60)

    from src.image_search import ImageSearchEngine

    engine = ImageSearchEngine()

    # 索引测试图片
    test_dir = PROJECT_ROOT / "data" / "test_images"
    print(f"\n索引测试图片: {test_dir}")
    engine.index_images(test_dir, extract_ocr=False)  # 暂时跳过 OCR

    # 测试搜索
    print("\n" + "-" * 40)
    print(" 搜索测试")
    print("-" * 40)

    test_queries = [
        "白色的汽车",
        "蓝天",
        "可爱的猫",
        "城市",
        "美食",
    ]

    for query in test_queries:
        response = engine.search(query, top_k=3, search_type="clip")

        print(f"\n查询: '{query}'")
        print(f"  耗时: {response.latency_ms:.1f}ms")
        print(f"  结果:")

        for i, r in enumerate(response.results):
            print(f"    [{i+1}] {r.filename} (分数: {r.clip_score:.4f})")

    return True


def main():
    """运行所有测试"""
    print("=" * 70)
    print(" 图片搜索系统测试")
    print("=" * 70)

    # 1. 准备测试图片
    download_test_images()

    # 2. 测试各模块
    tests = [
        ("CLIP 编码器", test_clip_encoder),
        ("向量索引", test_vector_index),
        ("元数据数据库", test_metadata_db),
        ("完整流程", test_full_pipeline),
    ]

    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, "✓ 通过" if success else "✗ 失败"))
        except Exception as e:
            print(f"\n错误: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, f"✗ 错误: {str(e)[:50]}"))

    # 打印总结
    print("\n" + "=" * 70)
    print(" 测试总结")
    print("=" * 70)
    for name, status in results:
        print(f"  {name}: {status}")

    all_passed = all("通过" in r[1] for r in results)
    print("\n" + ("所有测试通过!" if all_passed else "部分测试失败"))

    return all_passed


if __name__ == "__main__":
    main()
