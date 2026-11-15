import logging
import sys

def setup_logging(level: int = logging.INFO):
    """Централизованная настройка логирования для всего пайплайна (Best Practice)"""
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Вывод в консоль
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    
    # Настраиваем корневой логгер
    root_logger = logging.getLogger("rag_prep")
    root_logger.setLevel(level)
    
    # Очищаем старые хендлеры (чтобы не дублировались при повторном вызове)
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
        
    root_logger.addHandler(console_handler)
    return root_logger