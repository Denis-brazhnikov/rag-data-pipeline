import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class YandexGPTClient:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv("YANDEX_API_KEY"),
            base_url="https://llm.api.cloud.yandex.net/v1"  # Официальный OpenAI-совместимый эндпоинт [reference:3]
        )
        self.folder_id = os.getenv("YANDEX_FOLDER_ID")
        self.model_uri = f"gpt://{self.folder_id}/yandexgpt/latest"

    def get_answer(self, context: str, question: str) -> str:
        prompt = f"Контекст:\n{context}\n\nВопрос: {question}"
        try:
            response = self.client.chat.completions.create(
                model=self.model_uri,
                messages=[
                    {"role": "system", "content": "Отвечай только на основе контекста. Если ответа нет, скажи об этом."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Ошибка LLM: {e}"