import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("YANDEX_API_KEY")
folder_id = os.getenv("YANDEX_FOLDER_ID")

print("Folder ID:", folder_id)
print("API Key начинается с:", api_key[:5] if api_key else "НЕ НАЙДЕН")

client = OpenAI(
    api_key=api_key,
    base_url="https://llm.api.cloud.yandex.net/v1"
)

model_uri = f"gpt://{folder_id}/yandexgpt/latest"
print(f"Используемая модель: {model_uri}")
print("Отправляем запрос...")

try:
    response = client.chat.completions.create(
        model=model_uri,
        messages=[{"role": "user", "content": "Привет! Напиши короткое приветствие."}]
    )
    print("\n✅ ОТВЕТ ОТ YANDEXGPT:")
    print(response.choices[0].message.content)
except Exception as e:
    print("\n❌ ОШИБКА:")
    print(e)