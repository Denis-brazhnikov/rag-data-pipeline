import os
import logging
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from src.rag_prep.config import load_vector_store_config, load_embeddings_config
from src.rag_prep.llm_client import YandexGPTClient

logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self, vs_config_path: str = "config/vector_store.yaml", emb_config_path: str = "config/embeddings.yaml"):
        # 1. Загружаем конфиги
        self.vs_config = load_vector_store_config(vs_config_path)
        self.emb_config = load_embeddings_config(emb_config_path)
        
        # 2. Загружаем ту же модель эмбеддингов, что использовали для чанков
        print(f"🧠 Загрузка модели эмбеддингов {self.emb_config.embedding.model}...")
        self.embedder = SentenceTransformer(self.emb_config.embedding.model)
        
        # 3. Подключаемся к векторной базе Qdrant (Read-only)
        storage_path = self.vs_config.vector_store.local_storage_path
        print(f"🗄️ Подключение к Qdrant ({storage_path})...")
        self.qdrant = QdrantClient(path=storage_path)
        self.collection_name = self.vs_config.vector_store.collection_name
        
        # 4. Инициализируем клиент YandexGPT
        print("🤖 Инициализация LLM...")
        self.llm = YandexGPTClient()

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Ищет top-k релевантных чанков в Qdrant"""
        # Переводим текст вопроса в вектор
        query_vector = self.embedder.encode(query).tolist()
        
        # Ищем в базе
        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True
        )
        
        results = []
        for point in response.points:
            payload = point.payload or {}
            results.append({
                "text": payload.get("text", ""),
                "source": payload.get("source", "unknown"),
                "section": payload.get("section", ""),
                "score": point.score
            })
        return results

    def build_context(self, retrieved_chunks: list[dict]) -> str:
        """Собирает контекст из найденных чанков"""
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            part = (
                f"[Фрагмент {i}]\n"
                f"Источник: {chunk['source']} (Раздел: {chunk['section']})\n"
                f"Текст: {chunk['text']}\n"
            )
            context_parts.append(part)
        return "\n".join(context_parts)

    def ask(self, question: str, top_k: int = 3) -> dict:
        """Главный метод RAG: Поиск -> Контекст -> LLM -> Ответ"""
        print(f"\n❓ Вопрос: {question}")
        
        # 1. Retrieval
        chunks = self.retrieve(question, top_k)
        
        # 2. Context Builder
        context = self.build_context(chunks)
        
        # 3. LLM Call
        answer = self.llm.get_answer(context, question)
        
        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": chunks
        }

    def close(self):
        """Закрывает соединение с базой"""
        self.qdrant.close()