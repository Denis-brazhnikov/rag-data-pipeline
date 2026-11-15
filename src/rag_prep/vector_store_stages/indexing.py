import uuid
import logging
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from src.rag_prep.config import VectorStorePipelineConfig
from src.rag_prep.models import EmbeddedChunk

logger = logging.getLogger(__name__)

class QdrantIndexingStage:
    def __init__(self, config: VectorStorePipelineConfig):
        self.config = config
        self.collection_name = self.config.vector_store.collection_name

    def _get_distance_metric(self):
        """Преобразование строки из YAML в enum Qdrant (Слайд 19)"""
        dist = self.config.vector_store.distance.lower()
        if dist == "cosine":
            return qdrant_models.Distance.COSINE
        elif dist == "euclid":
            return qdrant_models.Distance.EUCLID
        elif dist == "dot":
            return qdrant_models.Distance.DOT
        else:
            raise ValueError(f"Неподдерживаемая метрика расстояния: {dist}")

    def _ensure_collection(self, client: QdrantClient):
        """Создание или пересоздание коллекции (Слайд 19)"""
        # Пересоздаем, если указано в конфиге
        if self.config.vector_store.recreate_collection:
            logger.info(f"Пересоздание коллекции {self.collection_name}...")
            client.delete_collection(collection_name=self.collection_name)
            
        # Создаем, если не существует
        if not client.collection_exists(collection_name=self.collection_name):
            logger.info(f"Создание коллекции {self.collection_name} с размерностью {self.config.vector_store.vector_size}...")
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=self.config.vector_store.vector_size,
                    distance=self._get_distance_metric()
                )
            )

    def _generate_point_id(self, chunk_id: str) -> str:
        """Генерация стабильного UUID5 на основе chunk_id (Слайд 22)"""
        namespace = uuid.NAMESPACE_URL
        unique_string = f"qdrant:{self.collection_name}:{chunk_id}"
        return str(uuid.uuid5(namespace, unique_string))

    def _create_point(self, chunk: EmbeddedChunk) -> qdrant_models.PointStruct:
        """Формирование точки для Qdrant (Слайд 21)"""
        point_id = self._generate_point_id(chunk.metadata.chunk_id or "unknown")
        
        # Извлекаем секцию, если она есть в lineage
        section = ""
        if chunk.metadata.lineage and "section_path" in chunk.metadata.lineage:
            path = chunk.metadata.lineage["section_path"]
            section = path[0] if path else ""

        payload = {
            "text": chunk.text,
            "chunk_id": chunk.metadata.chunk_id,
            "document_id": chunk.metadata.document_id,
            "source": chunk.metadata.source,
            "section": section,
            "embedding_model": chunk.metadata.model,
            "metadata": chunk.metadata.model_dump(mode="json") # Сохраняем всю остальную метадату
        }
        
        return qdrant_models.PointStruct(
            id=point_id,
            vector=chunk.embedding,
            payload=payload
        )

    def run(self, chunks: list[EmbeddedChunk], client: QdrantClient) -> None:
        print(f"🗄️ Индексация {len(chunks)} записей в Qdrant...")
        
        self._ensure_collection(client)
        
        batch_size = self.config.vector_store.batch_size
        total_loaded = 0
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            points = [self._create_point(chunk) for chunk in batch_chunks]
            
            # Загружаем батч с параметром wait=True, чтобы Qdrant подтвердил запись
            client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )
            
            total_loaded += len(points)
            print(f"   Загружено {total_loaded} из {len(chunks)} точек...")
            logger.info(f"Загружено {total_loaded} из {len(chunks)} точек.")

        print(f"✅ Индексация завершена. Всего загружено: {total_loaded}.")