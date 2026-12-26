# app.py
# ============================================================
# ТРЕБОВАНИЕ 6: Веб-приложение для прогноза свойств композитов
# Исправления по замечаниям:
# - Замечание 2: убран фильтр по Test R² (отбор по тесту);
#   показываются все модели; дефолт — per-target лучшая по CV;
#   рядом с прогнозом выводятся CV RMSE / CV R² / Test R² / Test RMSE;
#   предупреждение при R² ≤ 0.02.
# - Замечание 4: CV-колонка честно подписана как non-nested;
#   Dummy прогнан по CV (в metadata — nn_dummy_*).
# - Замечание 6: default_model_by_target (per-target), а не одно имя
#   на две цели; предупреждение о выходе за train-диапазон достижимо
#   (number_input без жёстких min/max); границы train — в help/caption.
# - Замечание 1: вывод отрицательного результата (предупреждения при
#   R²≈0 и при nn_r2 < 0).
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
    # метаданные (targets, saved_models, default_model_by_target,
    # models, nn_*)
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
        "Убедитесь, что ноутбук выполнен (ячейки 1–6) и папка model_artifacts "
        "загружена в репозиторий."
    )
    st.stop()


st.title("Прогноз свойств композиционных материалов")
st.markdown(
    "Введите характеристики компонентов композита для получения прогноза. "
    "**Важно:** на этих данных ни одна модель не превосходит постоянный прогноз "
    "(Dummy), а сеть рекомендации соотношения хуже среднего — см. предупреждения ниже."
)

# --- Выбор целевой переменной ---
target_options = metadata['targets']
selected_target = st.selectbox("Целевая переменная для прогноза:", target_options)

# --- Выбор модели (замечание 2: БЕЗ фильтра по Test R²) ---
# Показываем ВСЕ модели для выбранной цели. Дефолт — per-target лучшая по CV
# (metadata['default_model_by_target'][selected_target]).
models_info = metadata.get('models', {})
available_models = [
    key for key, info in models_info.items()
    if info.get('target') == selected_target
]
if not available_models:
    st.error(f"Для цели «{selected_target}» не найдено ни одной модели в metadata.")
    st.stop()

default_model_name = metadata.get('default_model_by_target', {}).get(
    selected_target, metadata.get('default_model')
)
default_key = next(
    (k for k in available_models if k.endswith(f"__{default_model_name}")), None
)
default_index = available_models.index(default_key) if default_key in available_models else 0

selected_model_key = st.selectbox("Модель для прогноза:", available_models, index=default_index)

# --- Поля ввода признаков (замечание 6) ---
# Последовательный порядок полей (не по колонкам).
# Дефолты — медианы train; границы train показываем в help/caption,
# но number_input НЕ ограничиваем жёстко min_value/max_value,
# чтобы предупреждение о выходе за train-диапазон было достижимым.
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
                min_value=None,
                max_value=None,
                step=0.1,
                format="%.4f",
                help=f"Диапазон train: {min_v:.4f} – {max_v:.4f}. "
                     f"Медиана train: {median:.4f}."
            )
            st.caption(
                f"«{col}»: train-диапазон {min_v:.4f} – {max_v:.4f}, "
                f"медиана {median:.4f}"
            )
    submitted = st.form_submit_button("Получить прогноз")

# --- Прогноз ---
if submitted:
    # Предупреждение о выходе за train-диапазон (замечание 6 — теперь достижимо)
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

            # --- Метрики модели рядом с прогнозом (замечание 2) ---
            info = models_info.get(selected_model_key, {})
            cv_rmse = info.get('cv_rmse_mean', np.nan)
            cv_rmse_std = info.get('cv_rmse_std', np.nan)
            cv_r2 = info.get('cv_r2_mean', np.nan)
            cv_r2_std = info.get('cv_r2_std', np.nan)
            test_r2 = info.get('test_r2', np.nan)
            test_rmse = info.get('test_rmse', np.nan)
            is_default = info.get('is_default', False)

            st.markdown("**Метрики выбранной модели:**")
            st.write(
                pd.DataFrame([{
                    'CV RMSE (best, non-nested)': cv_rmse,
                    'CV RMSE std': cv_rmse_std,
                    'CV R² (best, non-nested)': cv_r2,
                    'CV R² std': cv_r2_std,
                    'Test RMSE': test_rmse,
                    'Test R²': test_r2,
                    'Дефолт по CV': 'да' if is_default else 'нет',
                }])
            )

            # --- Предупреждение при R² ≈ 0 (замечание 2) ---
            # Порог 0.02: если и CV R², и Test R² ≤ 0.02 — модель не лучше среднего.
            if (not np.isnan(cv_r2) and cv_r2 <= 0.02) and \
               (not np.isnan(test_r2) and test_r2 <= 0.02):
                st.warning(
                    "Модель не превосходит постоянный прогноз: "
                    f"CV R² = {cv_r2:.4f}, Test R² = {test_r2:.4f} (оба ≤ 0.02). "
                    "Прогноз ненадёжен — на этих данных сигнала в 11 признаках нет."
                )
            elif not np.isnan(test_r2) and test_r2 <= 0.02:
                st.warning(
                    f"Test R² = {test_r2:.4f} ≤ 0.02 — модель на тесте не лучше среднего."
                )

            # --- Оговорка о non-nested CV (замечание 4) ---
            st.caption(
                "CV — non-nested: гиперпараметры выбраны на той же 10-фолдовой CV, "
                "что и отчётная; оценки оптимистичны."
            )
        except Exception as e:
            st.error(f"Ошибка при прогнозе: {e}")

# --- Рекомендация соотношения (замечание 4 / 3) ---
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

        # --- Метрики сети и Dummy (замечание 3/4) ---
        st.markdown("**Метрики сети и Dummy (CV и Test):**")
        st.write(
            pd.DataFrame([{
                'Архитектура': metadata.get('nn_arch'),
                'CV RMSE (best, non-nested)': metadata.get('nn_cv_rmse_mean'),
                'CV RMSE std': metadata.get('nn_cv_rmse_std'),
                'CV R² (best, non-nested)': metadata.get('nn_cv_r2_mean'),
                'CV R² std': metadata.get('nn_cv_r2_std'),
                'Test RMSE (исх.)': metadata.get('nn_test_rmse_orig'),
                'Test R²': metadata.get('nn_r2'),
                'Dummy CV RMSE': metadata.get('nn_dummy_cv_rmse_mean'),
                'Dummy CV RMSE std': metadata.get('nn_dummy_cv_rmse_std'),
                'Dummy CV R²': metadata.get('nn_dummy_cv_r2_mean'),
                'Dummy CV R² std': metadata.get('nn_dummy_cv_r2_std'),
                'Dummy Test R²': metadata.get('nn_dummy_test_r2'),
            }])
        )

        # --- Предупреждение при отрицательном R² сети (замечание 4) ---
        if metadata.get('nn_r2', -1) < 0:
            st.warning(
                f"Сеть для соотношения имеет отрицательный Test R² "
                f"({metadata.get('nn_r2')}) — рекомендация ненадёжна; "
                f"Dummy по CV: R² = {metadata.get('nn_dummy_cv_r2_mean')}, "
                f"RMSE = {metadata.get('nn_dummy_cv_rmse_mean')}."
            )
        # --- Предупреждение, если сеть не лучше Dummy по CV ---
        nn_cv = metadata.get('nn_cv_rmse_mean')
        dummy_cv = metadata.get('nn_dummy_cv_rmse_mean')
        if nn_cv is not None and dummy_cv is not None and nn_cv >= dummy_cv:
            st.warning(
                f"Сеть по CV не лучше Dummy: CV RMSE сети = {nn_cv}, "
                f"Dummy = {dummy_cv}. Рекомендация прогнозной силы не имеет."
            )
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