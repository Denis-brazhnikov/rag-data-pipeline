import json
from src.rag_prep.rag_system import RAGSystem

def main():
    print("🚀 Инициализация RAG-системы...")
    rag = RAGSystem()
    
    # 5 тестовых вопросов (согласно заданию)
    questions = [
        "Какой текст содержится в HTML документе?", # Вопрос на факт
        "Что описывается в статье про RAG?",        # Вопрос на факт
        "Какой заголовок у статьи?",                 # Вопрос на факт
        "Что сказано про дефицит денег и здоровья?", # Вопрос по конкретному (возможно, отсутствующему) фрагменту
        "Как зовут президента Марса?"                # Вопрос, ответа на который НЕТ в базе (проверка галлюцинаций)
    ]
    
    results = []
    
    for q in questions:
        # Получаем ответ
        result = rag.ask(q, top_k=3)
        results.append(result)
        
        # Выводим в консоль
        print("-" * 50)
        print(f"💬 ОТВЕТ: {result['answer']}")
        print("-" * 50)
        
    # Сохраняем результаты для сдачи
    with open("data/rag_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        
    print("\n✅ Результаты сохранены в data/rag_evaluation_results.json")
    rag.close()

if __name__ == "__main__":
    main()