from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

# ==========================================
# --- МОДЕЛИ ДЛЯ ЭТАПА 1: ПОДГОТОВКА ---
# ==========================================

class SourceFile(BaseModel):
    path: Path
    source: str
    file_name: str
    file_type: str
    source_hash: str
    size_bytes: int
    modified_at: datetime

class RawElement(BaseModel):
    source_file: SourceFile
    element_id: str
    element_index: int
    text: str
    element_type: str
    section: str
    section_path: List[str]
    metadata: Dict[str, Any] = Field(default_factory=dict)

class DocumentMetadata(BaseModel):
    id: str
    source: str
    section: str
    file_name: str
    file_type: str
    source_hash: str
    text_hash: str
    parent_ids: List[str] = Field(default_factory=list)
    origin_element_ids: List[str] = Field(default_factory=list)
    lineage: Dict[str, Any] = Field(default_factory=dict)
    hierarchy: Dict[str, Any] = Field(default_factory=dict)
    quality_signals: Dict[str, Any] = Field(default_factory=dict)

class PreparedDocument(BaseModel):
    text: str
    metadata: DocumentMetadata

# ==========================================
# --- МОДЕЛИ ДЛЯ ЭТАПА 2: ЧАНКИНГ ---
# ==========================================

class SemanticBlock(BaseModel):
    id: str
    text: str
    position: int
    start_char: int
    end_char: int
    token_count: int
    origin_element_ids: List[str] = Field(default_factory=list)

class ChunkMetadata(BaseModel):
    document_id: str
    position: int
    chunk_token_count: int
    chunk_size: int
    chunk_overlap: int
    chunking_strategy: str
    
    source: Optional[str] = None
    section: Optional[str] = None
    text_hash: Optional[str] = None
    parent_ids: List[str] = Field(default_factory=list)
    
    lineage: Dict[str, Any] = Field(default_factory=dict)
    hierarchy: Dict[str, Any] = Field(default_factory=dict)
    quality: Dict[str, Any] = Field(default_factory=dict)
    
    chunk_start_char: int
    chunk_end_char: int
    offset_strategy: str = "semantic_block_span"

class PreparedChunk(BaseModel):
    text: str
    metadata: ChunkMetadata

# ==========================================
# --- МОДЕЛИ ДЛЯ ЭТАПА 3: ЭМБЕДДИНГИ ---
# ==========================================

class EmbeddingMetadata(BaseModel):
    source: str
    document_id: str
    model: str
    dimensions: int
    embedding_hash: str
    pipeline_run_id: str
    created_at: datetime
    embedding_norm: Optional[float] = None
    
    chunk_id: Optional[str] = None
    text_hash: Optional[str] = None
    lineage: Dict[str, Any] = Field(default_factory=dict)
    hierarchy: Dict[str, Any] = Field(default_factory=dict)

class EmbeddedChunk(BaseModel):
    text: str
    embedding: List[float]
    metadata: EmbeddingMetadata

# ==========================================
# --- МОДЕЛИ ДЛЯ ЭТАПА 4: VECTOR STORE ---
# ==========================================

class VectorStoreValidationResult(BaseModel):
    """Результаты проверки корректности индекса (Слайд 25)"""
    embeddings_count: int
    collection_points_count: int
    count_mismatch: int
    missing_vector_count: int
    collection_vector_size_mismatch_count: int
    point_vector_size_mismatch_count: int
    distance_mismatch_count: int
    missing_payload_count: int
    missing_text_count: int
    missing_metadata_count: int
    has_errors: bool

class VectorSearchHit(BaseModel):
    """Модель одного найденного результата при поиске (Слайд 27)"""
    chunk_id: str
    score: float
    text: str
    metadata: Dict[str, Any]

class VectorSearchResult(BaseModel):
    """Модель результата тестового поиска (Слайд 27)"""
    query_chunk_id: str
    query_text: str
    hits: List[VectorSearchHit]
    is_self_match: bool  # True, если первым вернулся тот же чанк, который искали