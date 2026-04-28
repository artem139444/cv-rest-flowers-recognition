# Flowers Recognition REST Service

## Описание задачи
Классификация изображений цветов по 5 категориям с использованием ResNet-18 (transfer learning). Прикладное применение: Идентификация растений для приложений или e-commerce.

- Вход: Изображение (JPG/PNG, ≤5MB, ≤1024x1024).
- Выход: Предсказанный класс, вероятность, топ-классы.
- Классы: daisy, dandelion, rose, sunflower, tulip.

Архитектура:
- Модель: ResNet-18 (PyTorch), обучена на Flowers Recognition dataset.
- Препроцессинг: Resize 224x224, нормализация ImageNet.
- Сервис: FastAPI, эндпоинты /health и /predict.

## Установка и запуск
1. Клонируйте репозиторий: `git clone https://gitee.com/ваш_логин/cv-rest-service-flowers-recognition.git`
2. `cd cv-rest-service-flowers-recognition`
3. Создайте виртуальное окружение: `python -m venv env` и активируйте (`source env/bin/activate` на Linux/Mac, `env\Scripts\activate` на Windows).
4. `pip install -r requirements.txt`
5. `uvicorn main:app --reload --host 127.0.0.1 --port 8000`

Сервис: http://127.0.0.1:8000  
Доки: http://127.0.0.1:8000/docs

## Пример запроса
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@test.jpg"

## Пример ответа
```json
{
  "class": "rose",
  "probability": 0.92,
  "all_classes": {
    "rose": 0.92,
    "tulip": 0.05,
    "daisy": 0.02
  }
}
