# 📰 Sentiment Analysis for Financial News

## 📘 Описание проекта

Цель проекта — создать модель для **сентимент-анализа финансовых новостей** (positive / neutral / negative),  
которая помогает **трейдерам и инвесторам** оценивать эмоциональный фон новостного потока  
и принимать более взвешенные торговые решения.

---

## 📂 Структура проекта

PythonProject/
├── data/
│ ├── news_dataset.csv # исходный датасет с новостями
│ └── notebooks/
│ └── sentiment_analysis.ipynb # основной ноутбук проекта
├── models/
│ └── sentiment_pipeline_optuna.pkl # сохранённая финальная модель
├── requirements.txt # список зависимостей
├── main.py # вспомогательные скрипты
└── README.md # описание проекта

---

## ⚙️ Этапы работы

1. **Исследование и предобработка данных**
   - Очистка текста (стоп-слова, пунктуация, лемматизация);
   - Анализ распределения меток сентимента;
   - Обработка пропусков и несбалансированных классов.

2. **Векторизация и обучение моделей**
   - TF-IDF векторизация;
   - Базовые модели: Logistic Regression, LinearSVC, RandomForest;
   - Оптимизация гиперпараметров через **Optuna**.

3. **Оценка качества**
   - Метрики: Accuracy, Precision, Recall, F1, ROC-AUC;
   - Построение Confusion Matrix и ROC-кривых.

4. **Обнаружение аномалий**
   - Применение Isolation Forest для фильтрации выбросов;
   - Повторное обучение модели на очищенных данных.

5. **Финальная модель**
   - `TF-IDF + LogisticRegression (Optuna)` — F1 (weighted): **0.93**, ROC-AUC: **0.98**;
   - Сохранение пайплайна через `joblib` для продакшн-использования.

---

## 💡 Пример использования

```python
from joblib import load

# загрузка готовой модели
model = load("models/sentiment_pipeline_optuna.pkl")

text = "Bitcoin price plunges after new SEC regulations."
pred = model.predict([text])
print("📰 News sentiment:", pred[0])
Результат:
📰 News sentiment: negative
🧠 Результаты
Модель	Accuracy	F1 (weighted)	ROC-AUC
TF-IDF + Logistic Regression (Optuna)	0.93	0.93	0.978
TF-IDF + LinearSVC	0.92	0.92	—
TF-IDF + RandomForest	0.86	0.86	0.95
📊 Пример визуализации
(Вероятностное распределение по классам для одной новости)

🚀 Возможности развития
Fine-tuning моделей MiniLM / BERT для финансовых новостей;
Обновление модели на новых источниках (Bloomberg, CNBC, Reuters);
Создание REST API (FastAPI / Flask) для онлайн-анализатора новостей;
Встраивание в трейдерский дашборд с визуализацией "эмоционального фона" рынка;
Добавление Explainability (SHAP, LIME).
🧩 Технологии
Python 3.13
Pandas, NumPy, Scikit-learn
Optuna, Joblib
Matplotlib, Seaborn
Jupyter Notebook

👩‍💻 Автор
Anel Baltabayeva
Data Analyst | Machine Learning Enthusiast
📧 [anelka.baltabayeva@gmail.com]
🌐 GitHub Profile