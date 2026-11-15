import random
import logging
from qdrant_client import QdrantClient
from src.rag_prep.config import VectorStorePipelineConfig
from src.rag_prep.models import EmbeddedChunk, VectorSearchResult, VectorSearchHit

logger = logging.getLogger(__name__)

class QdrantSearchStage:
    def __init__(self, config: VectorStorePipelineConfig):
        self.config = config
        self.collection_name = self.config.vector_store.collection_name

    def run(self, chunks: list[EmbeddedChunk], client: QdrantClient) -> list[VectorSearchResult]:
        print("🔎 Выполнение тестовых поисковых запросов...")
        
        # Выбираем случайные чанки для теста
        sample_size = min(self.config.search.search_samples, len(chunks))
        test_samples = random.sample(chunks, sample_size)
        
        results = []
        
        for sample in test_samples:
            # Выполняем поиск по вектору
            response = client.query_points(
                collection_name=self.collection_name,
                query=sample.embedding,
                limit=self.config.search.limit,
                with_payload=True
            )
            
            hits = []
            for point in response.points:
                # Извлекаем данные из payload
                payload = point.payload or {}
                hit = VectorSearchHit(
                    chunk_id=payload.get("chunk_id", "unknown"),
                    score=point.score,
                    text=payload.get("text", ""),
                    metadata=payload.get("metadata", {})
                )
                hits.append(hit)
                
            # Проверяем, вернулся ли сам запрашиваемый чанк на первое место
            is_self_match = bool(hits and hits[0].chunk_id == sample.metadata.chunk_id)
            
            result = VectorSearchResult(
                query_chunk_id=sample.metadata.chunk_id or "unknown",
                query_text=sample.text,
                hits=hits,
                is_self_match=is_self_match
            )
            results.append(result)
            
            status = "✅ (Self-Match)" if is_self_match else "⚠️ (Не найден сам себя)"
            print(f"   Запрос '{sample.text[:30]}...' -> {len(hits)} результатов. {status}")

        return results