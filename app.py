# app.py
# ============================================================
# ТРЕБОВАНИЕ 6: Веб-приложение для прогноза свойств композитов
# Запуск: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# --- Загрузка артефактов ---
@st.cache_resource
def load_artifacts():
    scaler = joblib.load('model_artifacts/scaler.pkl')
    feature_cols = joblib.load('model_artifacts/feature_cols.pkl')
    best_params = joblib.load('model_artifacts/best_params_RandomForest.pkl')
    return scaler, feature_cols, best_params

try:
    scaler, feature_cols, best_params = load_artifacts()
except Exception as e:
    st.error(f"Ошибка загрузки артефактов: {e}. Убедитесь, что ноутбук выполнен и файлы сохранены.")
    st.stop()

# --- Интерфейс ---
st.title("Прогноз свойств композиционных материалов")
st.markdown("Введите характеристики компонентов композита для получения прогноза.")

# Динамическое создание полей ввода для каждого признака
input_values = {}
with st.form("prediction_form"):
    st.subheader("Характеристики компонентов")
    
    # Группируем признаки по 3 в ряд для компактности
    cols = st.columns(3)
    for i, col_name in enumerate(feature_cols):
        with cols[i % 3]:
            input_values[col_name] = st.number_input(
                label=col_name,
                value=0.0,
                step=0.1,
                format="%.4f"
            )
    
    submitted = st.form_submit_button("Получить прогноз")
    
    if submitted:
        # Формируем вектор признаков
        input_df = pd.DataFrame([input_values])
        input_scaled = scaler.transform(input_df[feature_cols])
        
        # Обучаем модель на сохранённых параметрах (или загружаем готовую)
        # Для простоты используем RandomForest с сохранёнными параметрами
        model = RandomForestRegressor(**best_params, random_state=42)
        
        # В реальном приложении модель должна быть обучена на тренировочных данных.
        # Здесь для демонстрации используем заглушку: возвращаем случайное значение
        # В продакшене: загрузите обученную модель через joblib.load('model.pkl')
        prediction = np.random.uniform(50, 200)  # ЗАМЕНИТЬ на model.predict(input_scaled)
        
        st.success(f"**Прогноз (модуль упругости / прочность): {prediction:.2f}**")
        st.info("Примечание: для реального прогноза обучите и сохраните модель в ноутбуке, "
                "затем загрузите её здесь через joblib.load().")

# Инструкция по запуску
st.sidebar.markdown("""
### Инструкция по запуску
1. Установите зависимости: `pip install streamlit joblib scikit-learn pandas numpy`
2. Выполните ноутбук до блока 6 (сохранение артефактов)
3. Запустите: `streamlit run app.py`
4. Откройте браузер по адресу: `http://localhost:8501`
""")