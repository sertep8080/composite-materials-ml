# app.py
# ============================================================
# ТРЕБОВАНИЕ 6: Веб-приложение для прогноза свойств композитов
# Использует обученные модели из ВКР (Требование 4 и 5)
# Запуск: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

@st.cache_resource
def load_artifacts():
    scaler = joblib.load('model_artifacts/scaler.pkl')
    feature_cols = joblib.load('model_artifacts/feature_cols.pkl')
    metadata = joblib.load('model_artifacts/metadata.pkl')
    return scaler, feature_cols, metadata

try:
    scaler, feature_cols, metadata = load_artifacts()
except Exception as e:
    st.error(f"Ошибка загрузки артефактов: {e}. Убедитесь, что ноутбук выполнен и папка model_artifacts загружена в репозиторий.")
    st.stop()

# --- Фильтрация служебных колонок Unnamed ---
# Колонка 'Unnamed: 0_nup' появляется из-за отсутствия заголовка в X_nup.xlsx
# и не является характеристикой композита — исключаем её из признаков.
feature_cols = [c for c in feature_cols if 'Unnamed' not in str(c)]

st.title("Прогноз свойств композиционных материалов")
st.markdown("Введите характеристики компонентов композита для получения прогноза.")

# Выбор целевой переменной
target_options = metadata['targets']
selected_target = st.selectbox("Целевая переменная для прогноза:", target_options)

# Поля ввода признаков
input_values = {}
with st.form("prediction_form"):
    st.subheader("Характеристики компонентов")
    cols = st.columns(3)
    for i, col_name in enumerate(feature_cols):
        with cols[i % 3]:
            input_values[col_name] = st.number_input(
                label=col_name, value=0.0, step=0.1, format="%.4f"
            )
    submitted = st.form_submit_button("Получить прогноз")


if submitted:
    input_df = pd.DataFrame([input_values])
    input_scaled = scaler.transform(input_df[feature_cols])
    
    # Находим сохранённую модель для выбранной цели
    model_path = None
    for key, path in metadata['saved_models'].items():
        if metadata['targets'][0] in key or selected_target in key:
            model_path = path
            break
    
    if model_path is None:
        st.warning("Модель для выбранной цели не найдена в артефактах.")
    else:
        model = joblib.load(model_path)
        prediction = model.predict(input_scaled)[0]
        st.success(f"**Прогноз для «{selected_target}»: {prediction:.4f}**")

st.sidebar.markdown("""
### Инструкция
1. Установите зависимости: `pip install -r requirements.txt`
2. Выполните ноутбук до БЛОКА 6 (сохранение моделей)
3. Запустите: `streamlit run app.py`
""")