from pydantic import BaseModel, Field
from typing import List, Optional
import yaml

class RunConfig(BaseModel):
    name: str = "rag_data_preparation"
    seed: int = 42

class PathConfig(BaseModel):
    input_dir: str = "data/raw"
    output_dir: str = "data/prepared"

class LoaderConfig(BaseModel):
    recursive: bool = True
    allowed_extensions: List[str] = [".pdf", ".txt", ".html", ".htm", ".md"]
    exclude_hidden: bool = True
    num_files_limit: Optional[int] = None

class ParserConfig(BaseModel):
    strategy: str = "fast"
    fail_on_error: bool = False

class CleaningConfig(BaseModel):
    min_chars: int = 12
    boilerplate_patterns: List[str] = [
        r"cookie|cookies|куки|cookie policy",
        r"подписаться|subscribe|newsletter",
        r"навигация|главное меню|menu",
        r"©|copyright|all rights reserved"
    ]

class NormalizationConfig(BaseModel):
    spacy_language: str = "ru"
    unicode_form: str = "NFKC"
    lowercase: bool = False

class DeduplicationConfig(BaseModel):
    enabled: bool = True
    threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    num_perm: int = Field(default=128, ge=16)
    shingle_size: int = 5
    min_tokens: int = 8

class StructuringConfig(BaseModel):
    group_by_section: bool = True

class LoggingConfig(BaseModel):
    level: str = "INFO"
    mlflow_enabled: bool = False
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment: str = "rag-data-preparation"

class PipelineConfig(BaseModel):
    run: RunConfig
    paths: PathConfig
    loader: LoaderConfig
    parser: ParserConfig
    cleaning: CleaningConfig
    normalization: NormalizationConfig
    deduplication: DeduplicationConfig
    structuring: StructuringConfig
    logging: LoggingConfig

def load_config(config_path: str = "config/default.yaml") -> PipelineConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    return PipelineConfig(**config_data)

# --- КОНФИГУРАЦИИ ДЛЯ CHUNKING ---

class ChunkingRunConfig(BaseModel):
    name: str = "rag_chunking"
    seed: int = 42

class ChunkingPathConfig(BaseModel):
    input_jsonl: str
    output_dir: str

class ChunkingSettingsConfig(BaseModel):
    strategy: str = "sentence"
    chunk_size: int = Field(default=220, ge=50, le=1000)
    chunk_overlap: int = Field(default=40, ge=0, le=200)
    max_chunk_tokens: int = Field(default=320, ge=100)
    tokenizer_model: str = "text-embedding-3-small"
    embedding_model: str = "text-embedding-3-small"
    preserve_section_boundaries: bool = True
    preserve_block_boundaries: bool = True

class ChunkingLoggingConfig(BaseModel):
    level: str = "INFO"
    mlflow_enabled: bool = False
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "rag-chunking"

class ChunkingPipelineConfig(BaseModel):
    run: ChunkingRunConfig
    paths: ChunkingPathConfig
    chunking: ChunkingSettingsConfig
    logging: ChunkingLoggingConfig

def load_chunking_config(config_path: str = "config/chunking.yaml") -> ChunkingPipelineConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    return ChunkingPipelineConfig(**config_data)

# --- КОНФИГУРАЦИИ ДЛЯ EMBEDDINGS ---

class EmbeddingSettingsConfig(BaseModel):
    provider: str = "sentence-transformers"
    model: str = "intfloat/multilingual-e5-small"
    dimensions: int = 384
    batch_size: int = 64
    max_input_tokens: int = 512
    max_batch_tokens: int = 8192
    l2_normalize: bool = True
    retry_attempts: int = 3
    retry_delay: int = 2

class EmbeddingPathConfig(BaseModel):
    input_jsonl: str
    output_dir: str

class EmbeddingsPipelineConfig(BaseModel):
    run: ChunkingRunConfig
    embedding: EmbeddingSettingsConfig
    paths: EmbeddingPathConfig
    logging: ChunkingLoggingConfig

def load_embeddings_config(config_path: str = "config/embeddings.yaml") -> EmbeddingsPipelineConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    return EmbeddingsPipelineConfig(**config_data)

# --- КОНФИГУРАЦИИ ДЛЯ VECTOR STORE ---

class VectorStoreSettingsConfig(BaseModel):
    provider: str = "qdrant"
    mode: str = "local"
    local_storage_path: str = "data/qdrant_storage"
    collection_name: str = "rag_chunks"
    vector_size: int = 384
    distance: str = "Cosine"
    recreate_collection: bool = True
    batch_size: int = 128

class VectorStoreSearchConfig(BaseModel):
    limit: int = 3
    search_samples: int = 3

class VectorStorePathConfig(BaseModel):
    input_jsonl: str
    output_dir: str

class VectorStorePipelineConfig(BaseModel):
    run: ChunkingRunConfig
    vector_store: VectorStoreSettingsConfig
    paths: VectorStorePathConfig
    search: VectorStoreSearchConfig
    logging: ChunkingLoggingConfig

def load_vector_store_config(config_path: str = "config/vector_store.yaml") -> VectorStorePipelineConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    return VectorStorePipelineConfig(**config_data)