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

# --- Загрузка артефактов ---
@st.cache_resource
def load_artifacts():
    scaler = joblib.load('model_artifacts/scaler.pkl')
    feature_cols = joblib.load('model_artifacts/feature_cols.pkl')
    metadata = joblib.load('model_artifacts/metadata.pkl')
    return scaler, feature_cols, metadata

try:
    scaler, feature_cols, metadata = load_artifacts()
except Exception as e:
    st.error(
        f"Ошибка загрузки артефактов: {e}. "
        "Убедитесь, что ноутбук выполнен и папка model_artifacts загружена в репозиторий."
    )
    st.stop()

# ВАЖНО: feature_cols уже не содержит Unnamed (удалены в ноутбуке до обучения scaler).
# Не фильтруем их здесь, чтобы набор признаков совпадал с тем, на котором обучался scaler.

st.title("Прогноз свойств композиционных материалов")
st.markdown("Введите характеристики компонентов композита для получения прогноза.")

# --- Выбор целевой переменной ---
target_options = metadata['targets']
selected_target = st.selectbox("Целевая переменная для прогноза:", target_options)

# --- Выбор модели (опционально: показать доступные модели для выбранной цели) ---
available_models = [
    key.split('__', 1)[1]
    for key in metadata['saved_models'].keys()
    if key.startswith(selected_target + '__')
]
selected_model_name = st.selectbox(
    "Модель для прогноза:",
    available_models if available_models else ["—"]
)

# --- Поля ввода признаков ---
input_values = {}
with st.form("prediction_form"):
    st.subheader("Характеристики компонентов")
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

# --- Прогноз ---
if submitted:
    input_df = pd.DataFrame([input_values])
    input_scaled = scaler.transform(input_df[feature_cols])

    # Точный выбор модели по ключу "<target>__<model_name>"
    model_key = f"{selected_target}__{selected_model_name}"
    model_path = metadata['saved_models'].get(model_key)

    if model_path is None:
        st.warning(
            f"Модель для «{selected_target}» / «{selected_model_name}» не найдена в артефактах."
        )
    else:
        try:
            model = joblib.load(model_path)
            prediction = model.predict(input_scaled)[0]
            st.success(f"**Прогноз для «{selected_target}»: {prediction:.4f}**")
            st.info(f"Использована модель: {selected_model_name} ({model_path})")
        except Exception as e:
            st.error(f"Ошибка при прогнозе: {e}")

# --- Инструкция в боковой панели ---
st.sidebar.markdown("""
### Инструкция
1. Установите зависимости: `pip install -r requirements.txt`
2. Выполните ноутбук до БЛОКА 6 (сохранение моделей)
3. Запустите: `streamlit run app.py`
""")