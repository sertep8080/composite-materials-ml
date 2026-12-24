# app.py
# ============================================================
# ТРЕБОВАНИЕ 6: Веб-приложение для прогноза свойств композитов
# Исправления по замечаниям:
# - Замечание 4: сеть подключена (рекомендация соотношения),
#   y_mean/y_std для обратного пересчёта, предупреждение при R²<0.
# - Замечание 5: дефолты и границы из train-статистик;
#   скрытие моделей с отрицательным R²; дефолт — лучшая по CV;
#   дискретный угол нашивки; последовательный порядок полей;
#   предупреждение о выходе за train-диапазон.
# - Замечание 6: пути к артефактам, совместимость с metadata.
# Запуск: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Загрузка артефактов ---
@st.cache_resource
def load_artifacts():
    # scaler — обучен на train, 11 признаков (10 + ratio) для регрессоров
    scaler = joblib.load('model_artifacts/scaler.pkl')
    # scaler_nn — обучен на train, 10 признаков (без ratio) для сети
    scaler_nn = joblib.load('model_artifacts/scaler_nn.pkl')
    # признаки: 11 для регрессоров, 10 для сети
    feature_cols_reg = joblib.load('model_artifacts/feature_cols_reg.pkl')
    feature_cols_nn = joblib.load('model_artifacts/feature_cols_nn.pkl')
    # статистики train (медианы, min/max) для дефолтов и границ
    train_stats = joblib.load('model_artifacts/train_stats.pkl')
    # метаданные (targets, saved_models, default_model, models, nn_r2)
    metadata = joblib.load('model_artifacts/metadata.pkl')
    # y_mean/y_std для обратного пересчёта сети в исходные единицы
    nn_target_scaler = joblib.load('model_artifacts/nn_target_scaler.pkl')
    return (scaler, scaler_nn, feature_cols_reg, feature_cols_nn,
            train_stats, metadata, nn_target_scaler)

try:
    (scaler, scaler_nn, feature_cols_reg, feature_cols_nn,
     train_stats, metadata, nn_target_scaler) = load_artifacts()
except Exception as e:
    st.error(
        f"Ошибка загрузки артефактов: {e}. "
        "Убедитесь, что ноутбук выполнен (ячейки 1–6) и папка model_artifacts загружена в репозиторий."
    )
    st.stop()

st.title("Прогноз свойств композиционных материалов")
st.markdown("Введите характеристики компонентов композита для получения прогноза.")

# --- Выбор целевой переменной ---
target_options = metadata['targets']
selected_target = st.selectbox("Целевая переменная для прогноза:", target_options)

# --- Выбор модели (замечание 5) ---
# Скрываем модели с отрицательным Test R² (они хуже среднего).
# Дефолт — модель, выбранная по CV (metadata['default_model']).
models_info = metadata.get('models', {})
available_models = [
    key for key, info in models_info.items()
    if info.get('target') == selected_target and info.get('test_r2', -1) >= 0
]
if not available_models:
    # Если все модели отрицательные — показываем все, но помечаем
    available_models = [
        key for key, info in models_info.items()
        if info.get('target') == selected_target
    ]
    st.warning("Все модели для этой цели имеют отрицательный Test R² — прогноз ненадёжен.")

# Сопоставление default_model (имя) с ключами <target>__<model_name>
default_model = metadata.get('default_model')
default_key = next(
    (k for k in available_models if k.endswith(f"__{default_model}")), None
)
default_index = available_models.index(default_key) if default_key in available_models else 0

selected_model_key = st.selectbox("Модель для прогноза:", available_models, index=default_index)

# --- Поля ввода признаков (замечание 5) ---
# Последовательный порядок полей (не по колонкам).
# Дефолты — медианы train; границы — min/max train.
# «Угол нашивки» — дискретный (0 или 90).
input_values = {}
with st.form("prediction_form"):
    st.subheader("Характеристики компонентов")
    for col in feature_cols_reg:
        st_stats = train_stats.get(col, {})
        if col == 'Угол нашивки, град':
            # Дискретный выбор: в данных 0 и 90
            input_values[col] = st.selectbox(col, [0, 90], index=0)
        else:
            median = float(st_stats.get('median', 0.0))
            min_v = float(st_stats.get('min', 0.0))
            max_v = float(st_stats.get('max', 100.0))
            input_values[col] = st.number_input(
                label=col,
                value=median,
                min_value=min_v,
                max_value=max_v,
                step=0.1,
                format="%.4f"
            )
    submitted = st.form_submit_button("Получить прогноз")

# --- Прогноз ---
if submitted:
    # Предупреждение о выходе за train-диапазон (замечание 5)
    for col in feature_cols_reg:
        st_stats = train_stats.get(col, {})
        val = input_values[col]
        if 'min' in st_stats and 'max' in st_stats:
            if not (st_stats['min'] <= val <= st_stats['max']):
                st.warning(
                    f"«{col}» = {val} вне диапазона train "
                    f"({st_stats['min']:.4f}–{st_stats['max']:.4f}) — прогноз может быть ненадёжен."
                )

    # Формируем входной вектор для регрессоров (11 признаков)
    input_df = pd.DataFrame([input_values])
    input_scaled = scaler.transform(input_df[feature_cols_reg])

    # Точный выбор модели по ключу <target>__<model_name>
    model_path = metadata['saved_models'].get(selected_model_key)

    if model_path is None:
        st.warning(f"Модель для «{selected_target}» / «{selected_model_key}» не найдена.")
    else:
        try:
            model = joblib.load(model_path)
            prediction = model.predict(input_scaled)[0]
            st.success(f"**Прогноз для «{selected_target}»: {prediction:.4f}**")
            st.info(f"Использована модель: {selected_model_key} ({model_path})")
        except Exception as e:
            st.error(f"Ошибка при прогнозе: {e}")

# --- Рекомендация соотношения (замечание 4) ---
# Сеть подключена как отдельный блок. Если сеть не показывает качества
# (R² < 0), выводим предупреждение, но не скрываем.
st.markdown("---")
st.subheader("Рекомендация соотношения матрица–наполнитель")

nn_model_path = metadata.get('nn_model')
if nn_model_path:
    try:
        model_nn = joblib.load(nn_model_path)
        y_mean = nn_target_scaler['y_mean']
        y_std = nn_target_scaler['y_std']

        # Для сети вход — 10 признаков без ratio; отдельный scaler_nn
        nn_input = {k: input_values[k] for k in feature_cols_nn}
        nn_df = pd.DataFrame([nn_input])
        nn_scaled = scaler_nn.transform(nn_df[feature_cols_nn])

        pred_scaled = model_nn.predict(nn_scaled)[0]
        # Обратный пересчёт в исходные единицы (замечание 4)
        pred_orig = pred_scaled * y_std + y_mean
        st.info(f"Рекомендуемое соотношение матрица–наполнитель: **{pred_orig:.4f}**")

        # Предупреждение при отрицательном R² сети (замечание 4)
        if metadata.get('nn_r2', -1) < 0:
            st.warning("Сеть для соотношения имеет отрицательный R² — рекомендация ненадёжна.")
    except Exception as e:
        st.warning(f"Не удалось получить рекомендацию соотношения: {e}")
else:
    st.info("Модель для рекомендации соотношения не подключена.")

# --- Инструкция в боковой панели ---
st.sidebar.markdown("""
### Инструкция
1. Установите зависимости: `pip install -r requirements.txt`
2. Выполните ноутбук (ячейки 1–6)
3. Запустите: `streamlit run app.py`
""")