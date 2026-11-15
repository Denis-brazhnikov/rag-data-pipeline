import typer
from src.rag_prep.config import (
    load_config, 
    load_chunking_config, 
    load_embeddings_config, 
    load_vector_store_config
)
from src.rag_prep.pipeline import (
    RagPreparationPipeline, 
    RagChunkingPipeline, 
    RagEmbeddingPipeline,
    RagVectorStorePipeline
)
from src.rag_prep.flow import (
    rag_data_preparation_flow, 
    chunking_flow, 
    embedding_flow,
    vector_store_flow
)
from src.rag_prep.embedding_stages.monitoring import setup_logging

# Настраиваем логирование один раз при запуске CLI
setup_logging()

app = typer.Typer(help="CLI для RAG Data Preparation, Chunking, Embeddings и Vector Store")

@app.callback()
def main():
    pass

@app.command("prepare")
def prepare_command(
    config_path: str = typer.Option("config/default.yaml", help="Путь к YAML конфигу подготовки"),
    no_prefect: bool = typer.Option(False, help="Запустить напрямую без Prefect")
):
    """Запускает пайплайн подготовки данных (Loading -> Export)."""
    
    if no_prefect:
        typer.echo("🚀 Прямой запуск пайплайна подготовки (без Prefect)...")
        config = load_config(config_path)
        pipeline = RagPreparationPipeline(config)
        pipeline.run()
    else:
        typer.echo("🌊 Запуск пайплайна подготовки через Prefect Flow...")
        rag_data_preparation_flow(config_path)


@app.command("chunk")
def chunk_command(
    config_path: str = typer.Option("config/chunking.yaml", help="Путь к YAML конфигу чанкинга"),
    no_prefect: bool = typer.Option(False, help="Запустить напрямую без Prefect")
):
    """Запускает пайплайн чанкинга документов (Loading -> Splitting -> Export)."""
    
    if no_prefect:
        typer.echo("✂️ Прямой запуск пайплайна чанкинга (без Prefect)...")
        config = load_chunking_config(config_path)
        pipeline = RagChunkingPipeline(config)
        pipeline.run()
    else:
        typer.echo("🌊 Запуск пайплайна чанкинга через Prefect Flow...")
        chunking_flow(config_path)


@app.command("embed")
def embed_command(
    config_path: str = typer.Option("config/embeddings.yaml", help="Путь к YAML конфигу эмбеддингов"),
    no_prefect: bool = typer.Option(False, help="Запустить напрямую без Prefect")
):
    """Запускает пайплайн расчета эмбеддингов (Loading -> Embedding -> Export)."""
    
    if no_prefect:
        typer.echo("🧠 Прямой запуск пайплайна эмбеддингов (без Prefect)...")
        config = load_embeddings_config(config_path)
        pipeline = RagEmbeddingPipeline(config)
        pipeline.run()
    else:
        typer.echo("🌊 Запуск пайплайна эмбеддингов через Prefect Flow...")
        embedding_flow(config_path)


@app.command("vector-store")
def vector_store_command(
    config_path: str = typer.Option("config/vector_store.yaml", help="Путь к YAML конфигу векторного хранилища"),
    no_prefect: bool = typer.Option(False, help="Запустить напрямую без Prefect")
):
    """Запускает пайплайн индексации и поиска в Qdrant (Loading -> Indexing -> Validation -> Search)."""
    
    if no_prefect:
        typer.echo("🗄️ Прямой запуск пайплайна Vector Store (без Prefect)...")
        config = load_vector_store_config(config_path)
        pipeline = RagVectorStorePipeline(config)
        pipeline.run()
    else:
        typer.echo("🌊 Запуск пайплайна Vector Store через Prefect Flow...")
        vector_store_flow(config_path)


if __name__ == "__main__":
    app()