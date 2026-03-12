"""
图片搜索系统配置
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

@dataclass
class CLIPConfig:
    """图像编码模型配置"""
    # 使用本地 Qwen3-VL-Embedding 模型
    model_name: str = str(PROJECT_ROOT / "models" / "Qwen3-VL-Embedding-2B")
    embedding_dim: int = 4096  # Qwen3 的维度
    batch_size: int = 128  # MAX_PIXELS 降到 128 后可用更大 batch
    device: str = "cuda"

@dataclass
class OCRConfig:
    """OCR 配置"""
    use_gpu: bool = True
    lang: str = "ch"  # ch=中英文混合, en=英文
    det_model_dir: Optional[str] = None  # 检测模型路径
    rec_model_dir: Optional[str] = None  # 识别模型路径

@dataclass
class IndexConfig:
    """向量索引配置"""
    # 索引类型:
    # - "Flat": 精确搜索，适合 <5万
    # - "IVF": 倒排索引，适合 5万-100万
    # - "HNSW": 图索引，高召回率，推荐100万-5000万
    # - "IVF_PQ": 压缩索引，适合 >5000万，省内存
    index_type: str = "auto"  # auto 会根据数据量自动选择

    # IVF 参数
    # nlist 会根据数据量自动调整: min(sqrt(n)*4, 4096)
    # 1w: ~400, 10w: ~1265, 100w: ~4000
    nlist: int = 4096   # 聚类中心数上限，实际会根据数据量调整
    nprobe: int = 64    # 搜索时探测的聚类数，nprobe=nlist/16~nlist/64

    # PQ 参数 (用于 IVF_PQ，亿级数据)
    m: int = 64         # 子向量数，必须能整除 embedding_dim
    nbits: int = 8      # 每个子向量的位数

    # HNSW 参数 (千万级推荐，高召回)
    hnsw_m: int = 48    # 每个节点的连接数，越大越准
    ef_construction: int = 400  # 构建时的搜索范围
    ef_search: int = 256  # 搜索时的范围

    # 路径
    index_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "index")

@dataclass
class DatabaseConfig:
    """元数据数据库配置"""
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "metadata.db")

@dataclass
class SearchConfig:
    """搜索配置"""
    top_k: int = 20  # 默认返回数量

    # 混合搜索权重
    clip_weight: float = 0.7   # CLIP 向量相似度权重
    ocr_weight: float = 0.3    # OCR 文字匹配权重

    # 过滤阈值
    min_clip_score: float = 0.2  # 最低 CLIP 相似度

@dataclass
class SystemConfig:
    """系统总配置"""
    clip: CLIPConfig = field(default_factory=CLIPConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    # 数据路径
    image_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "images")

    def __post_init__(self):
        # 确保目录存在
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.index.index_dir.mkdir(parents=True, exist_ok=True)
        self.database.db_path.parent.mkdir(parents=True, exist_ok=True)

# 默认配置实例
config = SystemConfig()
