# --- ИМПОРТЫ ДЛЯ ПАЙПЛАЙНА ПОДГОТОВКИ ДАННЫХ (ЭТАП 1) ---
from src.rag_prep.config import PipelineConfig, ChunkingPipelineConfig, EmbeddingsPipelineConfig, VectorStorePipelineConfig
from src.rag_prep.stages.loading import LlamaIndexLoadingStage
from src.rag_prep.stages.parsing import UnstructuredParsingStage
from src.rag_prep.stages.cleaning import TextCleaningStage
from src.rag_prep.stages.normalization import TextNormalizationStage
from src.rag_prep.stages.deduplication import DeduplicationStage
from src.rag_prep.stages.structuring import StructuringStage
from src.rag_prep.stages.exporting import ExportStage
from src.rag_prep.tracking import MLflowTracker

# --- ИМПОРТЫ ДЛЯ ПАЙПЛАЙНА ЧАНКИНГА (ЭТАП 2) ---
from src.rag_prep.chunking_stages.loading import PreparedDocumentLoadingStage
from src.rag_prep.chunking_stages.splitting import ChunkSplittingStage
from src.rag_prep.chunking_stages.validation import ChunkValidationStage
from src.rag_prep.chunking_stages.exporting import ChunkExportStage

# --- ИМПОРТЫ ДЛЯ ПАЙПЛАЙНА ЭМБЕДДИНГОВ (ЭТАП 3) ---
from src.rag_prep.embedding_stages.loading import EmbeddingLoadingStage
from src.rag_prep.embedding_stages.embedding import TextEmbeddingStage
from src.rag_prep.embedding_stages.validation import EmbeddingValidationStage
from src.rag_prep.embedding_stages.metrics import EmbeddingMetricsStage
from src.rag_prep.embedding_stages.exporting import EmbeddingExportStage

# --- ИМПОРТЫ ДЛЯ ПАЙПЛАЙНА VECTOR STORE (ЭТАП 4) ---
from src.rag_prep.vector_store_stages.loading import VectorStoreLoadingStage
from src.rag_prep.vector_store_stages.client import get_qdrant_client
from src.rag_prep.vector_store_stages.indexing import QdrantIndexingStage
from src.rag_prep.vector_store_stages.validation import QdrantValidationStage
from src.rag_prep.vector_store_stages.search import QdrantSearchStage
from src.rag_prep.vector_store_stages.exporting import VectorStoreExportStage

import uuid


class RagPreparationPipeline:
    """Пайплайн подготовки данных (Loading -> Parsing -> ... -> Export)"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
        self.loader = LlamaIndexLoadingStage(config.loader)
        self.parser = UnstructuredParsingStage(config.parser)
        self.cleaner = TextCleaningStage(config.cleaning)
        self.normalizer = TextNormalizationStage(config.normalization)
        self.deduplicator = DeduplicationStage(config.deduplication)
        self.structurer = StructuringStage(config.structuring)
        self.exporter = ExportStage(config)

    def run(self) -> dict:
        print("🚀 Запуск пайплайна подготовки данных для RAG...")
        
        print(f"📂 Загрузка из {self.config.paths.input_dir}...")
        sources = self.loader.run(self.config.paths.input_dir)
        print(f"   Найдено файлов: {len(sources)}")
        
        print("📄 Парсинг документов...")
        raw_elements = self.parser.run(sources)
        print(f"   Извлечено элементов: {len(raw_elements)}")
        
        print("🧹 Очистка текста и расчет Quality Signals...")
        cleaned_elements = self.cleaner.run(raw_elements)
        print(f"   Очищено элементов: {len(cleaned_elements)}")
        
        print("🔤 Нормализация текста (Unicode + spaCy)...")
        normalized_elements = self.normalizer.run(cleaned_elements)
        
        print("👯 Поиск дубликатов (Exact + MinHash)...")
        unique_elements = self.deduplicator.run(normalized_elements)
        print(f"   Осталось уникальных элементов: {len(unique_elements)}")
        
        print("🏗️ Структурирование и сборка метадаты (Lineage)...")
        prepared_docs = self.structurer.run(unique_elements)
        print(f"   Сформировано документов: {len(prepared_docs)}")
        
        counts = {
            "sources_count": len(sources),
            "raw_elements_count": len(raw_elements),
            "cleaned_elements_count": len(cleaned_elements),
            "unique_elements_count": len(unique_elements),
            "prepared_docs_count": len(prepared_docs)
        }
        
        print("💾 Сохранение результатов...")
        manifest = self.exporter.run(prepared_docs, counts)
        
        tracker = MLflowTracker(self.config)
        manifest_path = f"{self.config.paths.output_dir}/manifest.json"
        tracker.log_run(counts, manifest_path)
        
        print("✅ Пайплайн подготовки данных успешно завершен!")
        return manifest


class RagChunkingPipeline:
    """Пайплайн чанкинга (Loading -> Splitting -> Validation -> Export)"""
    
    def __init__(self, config: ChunkingPipelineConfig):
        self.config = config
        
        self.loader = PreparedDocumentLoadingStage(config)
        self.splitter = ChunkSplittingStage(config)
        self.validator = ChunkValidationStage(config)
        self.exporter = ChunkExportStage(config)

    def run(self) -> dict:
        print("🚀 Запуск пайплайна Chunking...")
        
        documents = self.loader.run()
        chunks = self.splitter.run(documents)
        valid_chunks, metrics = self.validator.run(chunks)
        manifest = self.exporter.run(valid_chunks, metrics)
        
        tracker = MLflowTracker(self.config)
        manifest_path = f"{self.config.paths.output_dir}/manifest.json"
        tracker.log_chunking_run(metrics, manifest_path)
        
        print("✅ Пайплайн Chunking успешно завершен!")
        return manifest


class RagEmbeddingPipeline:
    """Пайплайн расчета эмбеддингов (Loading -> Embedding -> Validation -> Metrics -> Export)"""
    
    def __init__(self, config: EmbeddingsPipelineConfig):
        self.config = config
        self.run_id = uuid.uuid4().hex
        
        self.loader = EmbeddingLoadingStage(config)
        self.embedder = TextEmbeddingStage(config, self.run_id)
        self.validator = EmbeddingValidationStage(config)
        self.metrics = EmbeddingMetricsStage()
        self.exporter = EmbeddingExportStage(config)

    def run(self) -> dict:
        print("🚀 Запуск пайплайна Embeddings...")
        
        chunks = self.loader.run()
        embedded_chunks = self.embedder.run(chunks)
        valid_embeddings = self.validator.run(embedded_chunks)
        metrics = self.metrics.run(valid_embeddings)
        manifest = self.exporter.run(valid_embeddings, metrics, self.run_id)
        
        tracker = MLflowTracker(self.config)
        manifest_path = f"{self.config.paths.output_dir}/manifest.json"
        tracker.log_embedding_run(metrics, manifest_path)
        
        print("✅ Пайплайн Embeddings успешно завершен!")
        return manifest


class RagVectorStorePipeline:
    """Пайплайн индексации и валидации в Qdrant (Loading -> Indexing -> Validation -> Search -> Export)"""
    
    def __init__(self, config: VectorStorePipelineConfig):
        self.config = config
        self.run_id = uuid.uuid4().hex
        
        self.loader = VectorStoreLoadingStage(config)
        self.indexer = QdrantIndexingStage(config)
        self.validator = QdrantValidationStage(config)
        self.searcher = QdrantSearchStage(config)
        self.exporter = VectorStoreExportStage(config)

    def run(self) -> dict:
        print("🚀 Запуск пайплайна Vector Store...")
        
        # Инициализация клиента Qdrant (локальный режим)
        client = get_qdrant_client(self.config)
        
        try:
            # 1. Loading
            chunks = self.loader.run()
            
            # 2. Indexing
            self.indexer.run(chunks, client)
            
            # 3. Validation
            validation_result = self.validator.run(chunks, client)
            
            # 4. Search (Smoke Test)
            search_results = self.searcher.run(chunks, client)
            
            # 5. Export
            manifest = self.exporter.run(validation_result, search_results, self.run_id)
            
            # 6. Tracking (MLflow)
            tracker = MLflowTracker(self.config)
            manifest_path = f"{self.config.paths.output_dir}/manifest.json"
            
            counts = {
                "embeddings_count": validation_result.embeddings_count,
                "collection_points_count": validation_result.collection_points_count,
                "count_mismatch": validation_result.count_mismatch,
                "has_errors": int(validation_result.has_errors),
                "self_matches": sum(1 for r in search_results if r.is_self_match)
            }
            tracker.log_vector_store_run(counts, manifest_path)
            
            print("✅ Пайплайн Vector Store успешно завершен!")
            return manifest
            
        finally:
            # Обязательно закрываем клиент, чтобы снять файловую блокировку Qdrant 
            client.close()