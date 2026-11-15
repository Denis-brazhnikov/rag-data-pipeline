import json
import math
import logging
from pathlib import Path
from src.rag_prep.models import EmbeddedChunk
from src.rag_prep.config import VectorStorePipelineConfig

logger = logging.getLogger(__name__)

class VectorStoreLoadingStage:
    def __init__(self, config: VectorStorePipelineConfig):
        self.config = config

    def run(self) -> list[EmbeddedChunk]:
        path = Path(self.config.paths.input_jsonl)
        if not path.exists():
            raise FileNotFoundError(f"Критическая ошибка: Файл эмбеддингов не найден по пути {path}")

        chunks = []
        expected_dim = self.config.vector_store.vector_size
        
        print(f"📂 Загрузка эмбеддингов из {path}...")
        logger.info(f"Загрузка эмбеддингов из {path}...")

        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                    chunk = EmbeddedChunk.model_validate(data)
                    
                    if not chunk.text.strip():
                        raise ValueError("Отсутствует или пустой текст чанка (text)")
                    if not chunk.metadata.chunk_id:
                        raise ValueError("Отсутствует ID чанка (metadata.chunk_id)")
                    if not chunk.metadata.document_id:
                        raise ValueError("Отсутствует ID документа (metadata.document_id)")
                    
                    if len(chunk.embedding) != expected_dim:
                        raise ValueError(
                            f"Неверная размерность вектора: ожидалось {expected_dim}, получено {len(chunk.embedding)}"
                        )
                        
                    if any(math.isnan(v) or math.isinf(v) for v in chunk.embedding):
                        raise ValueError("Вектор содержит некорректные значения (NaN, Infinity или -Infinity)")

                    chunks.append(chunk)

                except json.JSONDecodeError as e:
                    logger.error(f"Ошибка парсинга JSON на строке {line_num}: {e}")
                    raise ValueError(f"Ошибка парсинга JSON на строке {line_num}: {e}")
                except Exception as e:
                    logger.error(f"Ошибка валидации данных на строке {line_num}: {e}")
                    raise ValueError(f"Ошибка валидации на строке {line_num}: {e}")

        print(f"✅ Успешно загружено и проверено {len(chunks)} эмбеддингов.")
        logger.info(f"Успешно загружено {len(chunks)} эмбеддингов.")
        return chunks