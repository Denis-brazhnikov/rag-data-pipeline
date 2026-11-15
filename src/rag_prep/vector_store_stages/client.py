from pathlib import Path
from qdrant_client import QdrantClient
from src.rag_prep.config import VectorStorePipelineConfig

def get_qdrant_client(config: VectorStorePipelineConfig) -> QdrantClient:
    """Инициализация локального клиента Qdrant (Слайд 28)"""
    if config.vector_store.mode == "local":
        storage_path = Path(config.vector_store.local_storage_path)
        # Создаем папку, если её нет
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # В локальном режиме Qdrant хранит данные прямо в этой папке
        return QdrantClient(path=str(storage_path))
    else:
        # Для будущего production-режима (сервер)
        return QdrantClient(url="http://localhost:6333")