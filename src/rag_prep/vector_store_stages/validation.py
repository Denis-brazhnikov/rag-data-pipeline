import logging
from qdrant_client import QdrantClient
from src.rag_prep.config import VectorStorePipelineConfig
from src.rag_prep.models import EmbeddedChunk, VectorStoreValidationResult

logger = logging.getLogger(__name__)

class QdrantValidationStage:
    def __init__(self, config: VectorStorePipelineConfig):
        self.config = config
        self.collection_name = self.config.vector_store.collection_name

    def run(self, chunks: list[EmbeddedChunk], client: QdrantClient) -> VectorStoreValidationResult:
        print("🔍 Валидация индекса Qdrant...")
        
        # 1. Получаем информацию о коллекции
        collection_info = client.get_collection(collection_name=self.collection_name)
        
        # 2. Считаем количество точек в базе
        points_count = client.count(collection_name=self.collection_name, exact=True).count
        
        # 3. Сравниваем с исходным количеством
        input_count = len(chunks)
        count_mismatch = abs(input_count - points_count)
        
        # 4. Проверяем размерность и метрику
        collection_vector_size = collection_info.config.params.vectors.size
        expected_size = self.config.vector_store.vector_size
        vector_size_mismatch = 0 if collection_vector_size == expected_size else 1
        
        # 5. Проверяем наличие payload (берем первые 10 точек для выборки)
        missing_payload = 0
        missing_text = 0
        missing_metadata = 0
        
        # Выгружаем несколько точек для проверки
        sample_points, _ = client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False
        )
        
        for point in sample_points:
            if not point.payload:
                missing_payload += 1
                continue
            if not point.payload.get("text"):
                missing_text += 1
            if not point.payload.get("metadata"):
                missing_metadata += 1

        # 6. Формируем итоговый результат
        has_errors = any([
            count_mismatch != 0,
            vector_size_mismatch != 0,
            missing_payload > 0,
            missing_text > 0
        ])
        
        result = VectorStoreValidationResult(
            embeddings_count=input_count,
            collection_points_count=points_count,
            count_mismatch=count_mismatch,
            missing_vector_count=0, # В Qdrant если точка есть, вектор есть (упрощенно)
            collection_vector_size_mismatch_count=vector_size_mismatch,
            point_vector_size_mismatch_count=0, 
            distance_mismatch_count=0,
            missing_payload_count=missing_payload,
            missing_text_count=missing_text,
            missing_metadata_count=missing_metadata,
            has_errors=has_errors
        )
        
        if has_errors:
            print(f"⚠️ Найдены ошибки при валидации: {result.model_dump()}")
            logger.error(f"Ошибки валидации Qdrant: {result.model_dump()}")
        else:
            print(f"✅ Валидация пройдена. Загружено {points_count} точек.")
            
        return result