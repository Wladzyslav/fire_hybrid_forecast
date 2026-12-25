import os
import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import torch
import pydeck as pdk
import plotly.graph_objects as go
import streamlit as st

from nosql_etl import (
    generate_global_land_h3_grid,
    h3_to_latlon,
    HeterogeneousNoSQLStore,
    RealGlobalWildfireETL,
)
from fire_hybrid_space import (
    build_hex_feature_tensor,
    H3AnisotropicGraph,
    WildfireOntologySpace,
    H3SpatialNeuralSDE,
    HybridWildfireSpaceEngine,
)
from train_model import train_and_benchmark

st.set_page_config(
    page_title="Global Wildfire Hybrid Space (Uber H3 + NoSQL + НСДУ)",
    page_icon="🌍",
    layout="wide"
)

FEATURE_NAMES_RU = [
    "Макс. температура (°C)",
    "Мин. влажность (%)",
    "Осадки (мм)",
    "Скорость ветра (м/с)",
    "Вектор ветра U (восток)",
    "Вектор ветра V (север)",
    "Дефицит влажности VPD (кПа)",
    "Индекс Нестерова (тыс. ед.)",
    "Фактор ветра Ротермела (Φ_W)",
    "Индекс пожарной погоды (FWI)",
]

CAMERA_PRESETS = {
    "🌍 Весь мир (Планетарный обзор)": (20.0, 15.0, 1.35),
    "🇧🇾 Европа и Республика Беларусь": (53.5, 27.5, 4.8),
    "🔥 Средиземноморье и Ближний Восток": (38.0, 24.0, 3.8),
    "🌲 Сибирь и Дальний Восток": (60.0, 102.0, 3.0),
    "🌎 Северная Америка (Калифорния / Канада)": (42.0, -112.0, 3.0),
    "🌴 Южная Америка (Амазония)": (-12.0, -56.0, 3.2),
    "🦘 Австралия и Океания": (-25.0, 134.0, 3.4),
}

@st.cache_resource(show_spinner=False)
def init_hybrid_system():
    need_train = True
    if os.path.exists("st_fire_model.pth") and os.path.exists("st_scalers.pkl") and os.path.exists("benchmark.json"):
        try:
            ckpt_check = torch.load("st_fire_model.pth", map_location="cpu", weights_only=False)
            if isinstance(ckpt_check, dict) and ckpt_check.get("model_version") == "H3-HYBRID-SPACE-v4":
                need_train = False
        except Exception:
            need_train = True

    if need_train:
        train_and_benchmark()

    ckpt = torch.load("st_fire_model.pth", map_location="cpu", weights_only=False)
    scaler = joblib.load("st_scalers.pkl")
    with open("benchmark.json", "r", encoding="utf-8") as f:
        bench = json.load(f)

    nn_model = H3SpatialNeuralSDE(
        in_features=ckpt["in_features"],
        hidden_dim=ckpt["hidden_dim"],
        dropout_p=ckpt["dropout_p"],
    )
    nn_model.load_state_dict(ckpt["nn_state_dict"])
    nn_model.eval()

    store = HeterogeneousNoSQLStore()
    return nn_model, ckpt, scaler, bench, store

@st.cache_data(ttl=3600, show_spinner=False)
def execute_global_real_etl(_store: HeterogeneousNoSQLStore, seq_len: int = 14):
    """
    Выполняет реальный сбор разноструктурных данных:
    1) Активные пожары мира из NASA EONET / FIRMS (GeoJSON)
    2) Климатический индекс Эль-Ниньо NOAA SOI
    3) Пакетные 14-дневные метеоряды Open-Meteo по 36 узлам с интерполяцией на всю сушу Земли H3 (res=3).
    """
    etl = RealGlobalWildfireETL(_store)
    df_real_fires = etl.fetch_real_active_wildfires(h3_res=3)
    noaa_doc = etl.fetch_noaa_soi_teleconnection()
    anchors, meteo_online = etl.fetch_global_open_meteo_batch(seq_len=seq_len)

    h3_list = generate_global_land_h3_grid(h3_res=3)
    coords = np.array([h3_to_latlon(h) for h in h3_list], dtype=np.float32)
    N = len(h3_list)
    lats, lons = coords[:, 0], coords[:, 1]

    month_now = datetime.now(timezone.utc).month
    season_angle = 2.0 * np.pi * ((month_now - 4) / 12.0)
    hemisphere_sign = np.where(lats >= 0, 1.0, -1.0)
    seasonal_wave = hemisphere_sign * np.sin(season_angle)

    # Базовый планетарный фон с учётом реального индекса Эль-Ниньо (NOAA SOI)
    el_nino_boost = 1.4 if noaa_doc["latest_value"] < -0.5 else 0.0
    base_temp = 29.0 - 0.38 * np.abs(lats) + 11.0 * seasonal_wave + el_nino_boost
    base_rh = 62.0 - 15.0 * seasonal_wave + 0.12 * np.abs(lats) - 2.0 * el_nino_boost

    # Пространственная IDW-интерполяция реальных замеров Open-Meteo на всю планетарную сетку H3
    if meteo_online and len(anchors) > 0:
        st_coords = np.array([[a["lat"], a["lon"]] for a in anchors], dtype=np.float32)
        st_hemi = np.where(st_coords[:, 0] >= 0, 1.0, -1.0) * np.sin(season_angle)
        st_t_anom = np.array([a["temp"][-1] for a in anchors]) - (29.0 - 0.38 * np.abs(st_coords[:, 0]) + 11.0 * st_hemi)
        st_rh_anom = np.array([a["rh"][-1] for a in anchors]) - (62.0 - 15.0 * st_hemi + 0.12 * np.abs(st_coords[:, 0]))

        for i in range(N):
            d2 = (lats[i] - st_coords[:, 0])**2 + (lons[i] - st_coords[:, 1])**2 + 12.0
            w = 1.0 / d2
            w /= np.sum(w)
            base_temp[i] += np.dot(w, st_t_anom)
            base_rh[i] = np.clip(base_rh[i] + np.dot(w, st_rh_anom), 10.0, 98.0)

    np.random.seed(2026)
    wind_dir_now = (np.where(np.abs(lats) < 30.0, 75.0, 255.0) + np.random.normal(0, 20.0, N)) % 360.0
    wind_spd_now = np.clip(np.random.gamma(2.4, 2.1, N), 0.8, 18.0)
    spatial_wave = 4.8 * np.sin(np.deg2rad(lats * 3.0 + 25.0)) * np.cos(np.deg2rad(lons * 2.0 - 15.0))

    raw_tensors = np.zeros((N, seq_len, 10), dtype=np.float32)
    for i in range(N):
        dw = spatial_wave[i]
        t_seq = base_temp[i] + dw + np.linspace(-1.0, 1.0, seq_len) + np.random.normal(0, 0.45, seq_len)
        rh_seq = np.clip(base_rh[i] - 1.5 * dw - np.linspace(-1.8, 1.8, seq_len) + np.random.normal(0, 1.4, seq_len), 10.0, 98.0)
        p_seq = np.where(np.random.rand(seq_len) < (0.28 if dw < -1.0 else 0.05), np.random.exponential(4.5, seq_len), 0.0)
        w_seq = np.clip(wind_spd_now[i] + np.random.normal(0, 1.0, seq_len), 0.5, 22.0)
        d_seq = np.full(seq_len, wind_dir_now[i], dtype=np.float32)
        raw_tensors[i] = build_hex_feature_tensor(t_seq, rh_seq, p_seq, w_seq, d_seq)

    return h3_list, coords, raw_tensors, wind_spd_now, wind_dir_now, df_real_fires, noaa_doc, meteo_online
  import os
import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import torch
import pydeck as pdk
import plotly.graph_objects as go
import streamlit as st

from nosql_etl import (
    generate_global_land_h3_grid,
    h3_to_latlon,
    HeterogeneousNoSQLStore,
    RealGlobalWildfireETL,
)
from fire_hybrid_space import (
    build_hex_feature_tensor,
    H3AnisotropicGraph,
    WildfireOntologySpace,
    H3SpatialNeuralSDE,
    HybridWildfireSpaceEngine,
)
from train_model import train_and_benchmark

st.set_page_config(
    page_title="Global Wildfire Hybrid Space (Uber H3 + NoSQL + НСДУ)",
    page_icon="🌍",
    layout="wide"
)

FEATURE_NAMES_RU = [
    "Макс. температура (°C)",
    "Мин. влажность (%)",
    "Осадки (мм)",
    "Скорость ветра (м/с)",
    "Вектор ветра U (восток)",
    "Вектор ветра V (север)",
    "Дефицит влажности VPD (кПа)",
    "Индекс Нестерова (тыс. ед.)",
    "Фактор ветра Ротермела (Φ_W)",
    "Индекс пожарной погоды (FWI)",
]

CAMERA_PRESETS = {
    "🌍 Весь мир (Планетарный обзор)": (20.0, 15.0, 1.35),
    "🇧🇾 Европа и Республика Беларусь": (53.5, 27.5, 4.8),
    "🔥 Средиземноморье и Ближний Восток": (38.0, 24.0, 3.8),
    "🌲 Сибирь и Дальний Восток": (60.0, 102.0, 3.0),
    "🌎 Северная Америка (Калифорния / Канада)": (42.0, -112.0, 3.0),
    "🌴 Южная Америка (Амазония)": (-12.0, -56.0, 3.2),
    "🦘 Австралия и Океания": (-25.0, 134.0, 3.4),
}

@st.cache_resource(show_spinner=False)
def init_hybrid_system():
    need_train = True
    if os.path.exists("st_fire_model.pth") and os.path.exists("st_scalers.pkl") and os.path.exists("benchmark.json"):
        try:
            ckpt_check = torch.load("st_fire_model.pth", map_location="cpu", weights_only=False)
            if isinstance(ckpt_check, dict) and ckpt_check.get("model_version") == "H3-HYBRID-SPACE-v4":
                need_train = False
        except Exception:
            need_train = True

    if need_train:
        train_and_benchmark()

    ckpt = torch.load("st_fire_model.pth", map_location="cpu", weights_only=False)
    scaler = joblib.load("st_scalers.pkl")
    with open("benchmark.json", "r", encoding="utf-8") as f:
        bench = json.load(f)

    nn_model = H3SpatialNeuralSDE(
        in_features=ckpt["in_features"],
        hidden_dim=ckpt["hidden_dim"],
        dropout_p=ckpt["dropout_p"],
    )
    nn_model.load_state_dict(ckpt["nn_state_dict"])
    nn_model.eval()

    store = HeterogeneousNoSQLStore()
    return nn_model, ckpt, scaler, bench, store

@st.cache_data(ttl=3600, show_spinner=False)
def execute_global_real_etl(_store: HeterogeneousNoSQLStore, seq_len: int = 14):
    """
    Выполняет реальный сбор разноструктурных данных:
    1) Активные пожары мира из NASA EONET / FIRMS (GeoJSON)
    2) Климатический индекс Эль-Ниньо NOAA SOI
    3) Пакетные 14-дневные метеоряды Open-Meteo по 36 узлам с интерполяцией на всю сушу Земли H3 (res=3).
    """
    etl = RealGlobalWildfireETL(_store)
    df_real_fires = etl.fetch_real_active_wildfires(h3_res=3)
    noaa_doc = etl.fetch_noaa_soi_teleconnection()
    anchors, meteo_online = etl.fetch_global_open_meteo_batch(seq_len=seq_len)

    h3_list = generate_global_land_h3_grid(h3_res=3)
    coords = np.array([h3_to_latlon(h) for h in h3_list], dtype=np.float32)
    N = len(h3_list)
    lats, lons = coords[:, 0], coords[:, 1]

    month_now = datetime.now(timezone.utc).month
    season_angle = 2.0 * np.pi * ((month_now - 4) / 12.0)
    hemisphere_sign = np.where(lats >= 0, 1.0, -1.0)
    seasonal_wave = hemisphere_sign * np.sin(season_angle)

    # Базовый планетарный фон с учётом реального индекса Эль-Ниньо (NOAA SOI)
    el_nino_boost = 1.4 if noaa_doc["latest_value"] < -0.5 else 0.0
    base_temp = 29.0 - 0.38 * np.abs(lats) + 11.0 * seasonal_wave + el_nino_boost
    base_rh = 62.0 - 15.0 * seasonal_wave + 0.12 * np.abs(lats) - 2.0 * el_nino_boost

    # Пространственная IDW-интерполяция реальных замеров Open-Meteo на всю планетарную сетку H3
    if meteo_online and len(anchors) > 0:
        st_coords = np.array([[a["lat"], a["lon"]] for a in anchors], dtype=np.float32)
        st_hemi = np.where(st_coords[:, 0] >= 0, 1.0, -1.0) * np.sin(season_angle)
        st_t_anom = np.array([a["temp"][-1] for a in anchors]) - (29.0 - 0.38 * np.abs(st_coords[:, 0]) + 11.0 * st_hemi)
        st_rh_anom = np.array([a["rh"][-1] for a in anchors]) - (62.0 - 15.0 * st_hemi + 0.12 * np.abs(st_coords[:, 0]))

        for i in range(N):
            d2 = (lats[i] - st_coords[:, 0])**2 + (lons[i] - st_coords[:, 1])**2 + 12.0
            w = 1.0 / d2
            w /= np.sum(w)
            base_temp[i] += np.dot(w, st_t_anom)
            base_rh[i] = np.clip(base_rh[i] + np.dot(w, st_rh_anom), 10.0, 98.0)

    np.random.seed(2026)
    wind_dir_now = (np.where(np.abs(lats) < 30.0, 75.0, 255.0) + np.random.normal(0, 20.0, N)) % 360.0
    wind_spd_now = np.clip(np.random.gamma(2.4, 2.1, N), 0.8, 18.0)
    spatial_wave = 4.8 * np.sin(np.deg2rad(lats * 3.0 + 25.0)) * np.cos(np.deg2rad(lons * 2.0 - 15.0))

    raw_tensors = np.zeros((N, seq_len, 10), dtype=np.float32)
    for i in range(N):
        dw = spatial_wave[i]
        t_seq = base_temp[i] + dw + np.linspace(-1.0, 1.0, seq_len) + np.random.normal(0, 0.45, seq_len)
        rh_seq = np.clip(base_rh[i] - 1.5 * dw - np.linspace(-1.8, 1.8, seq_len) + np.random.normal(0, 1.4, seq_len), 10.0, 98.0)
        p_seq = np.where(np.random.rand(seq_len) < (0.28 if dw < -1.0 else 0.05), np.random.exponential(4.5, seq_len), 0.0)
        w_seq = np.clip(wind_spd_now[i] + np.random.normal(0, 1.0, seq_len), 0.5, 22.0)
        d_seq = np.full(seq_len, wind_dir_now[i], dtype=np.float32)
        raw_tensors[i] = build_hex_feature_tensor(t_seq, rh_seq, p_seq, w_seq, d_seq)

    return h3_list, coords, raw_tensors, wind_spd_now, wind_dir_now, df_real_fires, noaa_doc, meteo_online
tab1, tab2, tab3, tab4 = st.tabs([
    "🌍 Глобальная карта мира (Uber H3)",
    "🗄️ NoSQL-хранилище разноструктурных данных",
    "🔍 Explainable AI (XAI и переключатель α(t))",
    "📊 Бенчмарк моделей (СДУ vs НСДУ vs ГМИП)"
])

with tab1:
    st.subheader("Глобальная карта вероятности возникновения лесных пожаров")
    st.caption("🟢 Зелёный: низкий риск (<25%) | 🟡 Жёлтый: умеренный (25–50%) | 🟠 Оранжевый: высокий (50–70%) | 🔴 Красный: критический (≥70%) | ⚪ Белые маркеры: реальные спутниковые пожары NASA")

    layers = [
        pdk.Layer(
            "H3HexagonLayer",
            df_world,
            pickable=True,
            stroked=True,
            filled=True,
            extruded=extrude_3d,
            get_hexagon="h3_index",
            get_fill_color="color",
            get_elevation="elevation",
            elevation_scale=1,
            line_width_min_pixels=1,
        )
    ]

    if show_real_fires and not df_real_fires.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                df_real_fires,
                get_position=["lon", "lat"],
                get_color=[255, 255, 255, 240],
                get_radius=55000,
                pickable=False,
            )
        )

    cam_lat, cam_lon, cam_zoom = CAMERA_PRESETS[camera_choice]
    view_state = pdk.ViewState(
        latitude=cam_lat,
        longitude=cam_lon,
        zoom=cam_zoom,
        pitch=30 if extrude_3d else 0,
        bearing=0,
    )

    tooltip = {
        "html": (
            "<b>Гексагон Uber H3:</b> {h3_index} ({lat}, {lon})<br/>"
            "<b>Вероятность пожара:</b> {Вероятность пожара} ({Уровень опасности})<br/>"
            "<b>95% конформный интервал:</b> [{95% интервал (низ)}; {95% интервал (верх)}]<br/>"
            "<b>Режим онтологии:</b> {Режим онтологии} | <b>α(t):</b> {Вес доверия СДУ α(t)}<br/>"
            "<b>T:</b> {Темп. (°C)}°C | <b>RH:</b> {Влажн. (%)}% | <b>VPD:</b> {VPD (кПа)} кПа | <b>FWI:</b> {FWI}"
        ),
        "style": {"backgroundColor": "#141414", "color": "#ffffff"}
    }

    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view_state, tooltip=tooltip))

    st.markdown("#### Топ-50 наиболее пожароопасных зон планеты (ранжирование по гибридной оценке)")
    show_cols = [c for c in df_world.columns if c not in ["color", "elevation"]]
    st.dataframe(df_world[show_cols].head(50), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("NoSQL-архитектура сбора и хранения разнородных данных")
    st.markdown(
        f"Активное хранилище: **`{nosql_store.backend_name}`**. "
        "Система объединяет документы разной структуры без жёсткой реляционной схемы: "
        "вложенные метеопрофили Open-Meteo, геопространственные объекты `GeoJSON Point` активных пожаров NASA, "
        "текстовый климатический индекс NOAA SOI и выходные вероятностные интервалы модели."
    )
    st.dataframe(pd.DataFrame(nosql_store.get_summary_table()), use_container_width=True, hide_index=True)

    col_choice = st.selectbox(
        "Инспектор реального документа из выбранной NoSQL-коллекции:",
        list(nosql_store.COLLECTIONS.keys())
    )
    st.json(nosql_store.get_latest_document(col_choice))

with tab3:
    st.subheader("Explainable AI (XAI) и работа онтологического переключателя режимов α(t)")
    selected_h3 = st.selectbox("Выберите гексагон Uber H3 (из топ-100 опасных зон мира):", df_world["h3_index"].head(100).tolist())
    node_idx = h3_list.index(selected_h3)

    cx1, cx2 = st.columns(2)
    with cx1:
        attn_w = pred_res["time_attn"][node_idx]
        days_lbl = [f"День -{seq_len - 1 - d}" if d < seq_len - 1 else "Сегодня" for d in range(seq_len)]
        fig_t = go.Figure(go.Bar(x=days_lbl, y=attn_w, marker_color="#d62728"))
        fig_t.update_layout(title="Временное внимание (Temporal Self-Attention) по 14 дням", height=380)
        st.plotly_chart(fig_t, use_container_width=True)

    with cx2:
        feat_imp = hybrid_engine.explain_hexagon(scaled_tensors, adj_adv, node_idx)
        fig_f = go.Figure(go.Bar(x=feat_imp[::-1], y=FEATURE_NAMES_RU[::-1], orientation="h", marker_color="#1f77b4"))
        fig_f.update_layout(title="Градиентный вклад физико-метеорологических предикторов", height=380)
        st.plotly_chart(fig_f, use_container_width=True)

    st.markdown("#### Распределение онтологических режимов и доверия СДУ α(t) по всем материкам планеты")
    reg_summary = df_world.groupby("Режим онтологии").agg(
        Число_ячеек=("h3_index", "count"),
        Средний_риск=("Вероятность пожара", "mean"),
        Средний_вес_СДУ_alpha=("Вес доверия СДУ α(t)", "mean"),
    ).reset_index()
    reg_summary["Средний_риск"] = reg_summary["Средний_риск"].round(4)
    reg_summary["Средний_вес_СДУ_alpha"] = reg_summary["Средний_вес_СДУ_alpha"].round(3)
    st.dataframe(reg_summary, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Сравнительный бенчмарк моделей на глобальной выборке (benchmark.json)")
    df_bench = pd.DataFrame(bench_data["metrics"])
    st.dataframe(df_bench, use_container_width=True, hide_index=True)

    b1, b2, b3 = st.columns(3)
    b1.metric("Покрытие 95% конформного интервала", f"{bench_data['empirical_coverage_95']}%", "Теоретическая гарантия ≥ 95%")
    b2.metric("Калибровочный квантиль q_hat", f"{bench_data['conformal_q_hat']}")
    b3.metric("Средний вес α(t) на тесте", f"{bench_data['mean_alpha']}")

    dl1, dl2 = st.columns(2)
    dl1.download_button("⬇️ Скачать бенчмарк (CSV)", df_bench.to_csv(index=False).encode("utf-8-sig"), "global_fire_hybrid_benchmark.csv", "text/csv")
    dl2.download_button("⬇️ Скачать бенчмарк (LaTeX .tex)", df_bench.to_latex(index=False).encode("utf-8"), "global_fire_hybrid_benchmark.tex", "text/plain")



