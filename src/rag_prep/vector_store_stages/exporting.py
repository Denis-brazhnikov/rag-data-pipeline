import json
import shutil
import tempfile
import logging
from pathlib import Path
from datetime import datetime
from src.rag_prep.config import VectorStorePipelineConfig
from src.rag_prep.models import VectorStoreValidationResult, VectorSearchResult

logger = logging.getLogger(__name__)

class VectorStoreExportStage:
    def __init__(self, config: VectorStorePipelineConfig):
        self.config = config

    def run(self, validation: VectorStoreValidationResult, search_results: list[VectorSearchResult], run_id: str) -> dict:
        print("💾 Сохранение артефактов Vector Store...")
        output_dir = Path(self.config.paths.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        manifest = {
            "run_id": run_id,
            "created_at": datetime.now().isoformat(),
            "vector_store": self.config.vector_store.provider,
            "collection_name": self.config.vector_store.collection_name,
            "embeddings_count": validation.embeddings_count,
            "collection_points_count": validation.collection_points_count,
            "has_errors": validation.has_errors,
            "config": self.config.model_dump(mode='json'),
            "outputs": {
                "validation": str(output_dir / "validation.json"),
                "search_results": str(output_dir / "search_results.json")
            }
        }

        with tempfile.TemporaryDirectory(dir=output_dir) as temp_dir:
            temp_path = Path(temp_dir)
            
            # 1. Validation JSON
            with open(temp_path / "validation.json", "w", encoding="utf-8") as f:
                json.dump(validation.model_dump(mode='json'), f, ensure_ascii=False, indent=2)
                
            # 2. Search Results JSON
            search_list = [r.model_dump(mode='json') for r in search_results]
            with open(temp_path / "search_results.json", "w", encoding="utf-8") as f:
                json.dump(search_list, f, ensure_ascii=False, indent=2)
                
            # 3. Manifest JSON
            with open(temp_path / "manifest.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)

            # Переносим файлы
            for file_name in ["validation.json", "search_results.json", "manifest.json"]:
                shutil.move(str(temp_path / file_name), str(output_dir / file_name))
                
        print(f"✅ Артефакты сохранены в {output_dir}")
        return manifest