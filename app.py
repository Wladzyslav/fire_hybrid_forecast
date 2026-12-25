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

    el_nino_boost = 1.4 if noaa_doc["latest_value"] < -0.5 else 0.0
    base_temp = 29.0 - 0.38 * np.abs(lats) + 11.0 * seasonal_wave + el_nino_boost
    base_rh = 62.0 - 15.0 * seasonal_wave + 0.12 * np.abs(lats) - 2.0 * el_nino_boost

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
st.title("🌍 Глобальная система прогнозирования лесных пожаров (Uber H3 + NoSQL + ГМИП)")
st.markdown(
    "Интеграция **гибридной модели интеллектуального пространства** (Онтология Лина + Физический СДУ + Графовый НСДУ) "
    "с конвейером сбора и хранения **разноструктурных геоданных (NoSQL)** на планетарной сетке **Uber H3 (res = 3)**."
)

with st.spinner("Загрузка весов гибридной модели и инициализация NoSQL-хранилища..."):
    nn_model, ckpt, scaler, bench_data, nosql_store = init_hybrid_system()

st.sidebar.header("🗺️ Навигация по планете")
camera_choice = st.sidebar.selectbox("Регион фокусировки:", list(CAMERA_PRESETS.keys()), index=0)
show_real_fires = st.sidebar.checkbox("Показать реальные очаги NASA EONET / FIRMS", value=True)
extrude_3d = st.sidebar.checkbox("3D-высота гексагонов по вероятности", value=False)

st.sidebar.markdown("---")
st.sidebar.header("🧠 Параметры интеллектуального пространства")
onto_weight = st.sidebar.slider("Вес онтологической метрики Лина", 0.0, 1.0, 0.45, step=0.05)
beta_gate = st.sidebar.slider("Крутизна шлюзования режимов (β)", 2.0, 12.0, 6.5, step=0.5)
gamma_gate = st.sidebar.slider("Порог переключения СДУ ↔ НСДУ (γ)", 0.25, 0.75, 0.50, step=0.02)

st.sidebar.markdown("---")
st.sidebar.header("🧪 Стресс-сценарий («Что если»)")
delta_temp = st.sidebar.slider("Глобальная аномалия температуры ΔT (°C)", -4.0, 12.0, 0.0, step=0.5)
delta_rh = st.sidebar.slider("Изменение влажности воздуха ΔRH (%)", -25.0, 15.0, 0.0, step=2.0)
wind_mult = st.sidebar.slider("Множитель скорости ветра", 0.5, 2.2, 1.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.info(f"**Активный NoSQL-бэкенд:**\n{nosql_store.backend_name}")

h3_list, coords, raw_base, wind_spd_base, wind_dir_now, df_real_fires, noaa_doc, meteo_online = execute_global_real_etl(nosql_store, seq_len=14)
N = len(h3_list)
seq_len = 14

raw_tensors = raw_base.copy()
raw_tensors[:, :, 0] += delta_temp
raw_tensors[:, :, 1] = np.clip(raw_tensors[:, :, 1] + delta_rh, 5.0, 100.0)
raw_tensors[:, :, 3] *= wind_mult
raw_tensors[:, :, 6] = np.maximum(raw_tensors[:, :, 6] + 0.14 * delta_temp - 0.03 * delta_rh, 0.0)
raw_tensors[:, :, 9] = np.maximum(raw_tensors[:, :, 9] * (1.0 + 0.08 * delta_temp) * wind_mult, 0.0)
wind_spd_now = wind_spd_base * wind_mult

@st.cache_data(show_spinner=False)
def run_planet_hybrid_inference(_h3_list, _raw_t, _w_spd, _w_dir, _onto_w, _beta, _gamma):
    gb = H3AnisotropicGraph(k_ring=1, advection_strength=0.70, sigma_dist_km=65.0)
    adj_adv, _ = gb.build_matrices(_h3_list, _w_spd, _w_dir)

    scaled_t = scaler.transform(_raw_t.reshape(-1, 10)).reshape(len(_h3_list), 14, 10).astype(np.float32)
    onto = WildfireOntologySpace(onto_weight=_onto_w, beta=_beta, gamma=_gamma)
    engine = HybridWildfireSpaceEngine(nn_model=nn_model, onto_space=onto, q_hat=ckpt["q_hat"])
    engine.set_reference_distributions(ckpt["ref_sde"], ckpt["ref_dl"])

    res = engine.predict_global_risk(_raw_t, scaled_t, adj_adv, n_mc_nn=14)
    return res, scaled_t, adj_adv, engine

pred_res, scaled_tensors, adj_adv, hybrid_engine = run_planet_hybrid_inference(
    h3_list, raw_tensors, wind_spd_now, wind_dir_now, onto_weight, beta_gate, gamma_gate
)
def prob_to_rgba(p: float):
    if p < 0.25:
        t = p / 0.25
        return [int(34 + 190 * t), int(185 + 35 * t), int(65 - 35 * t), 175]
    elif p < 0.55:
        t = (p - 0.25) / 0.30
        return [int(224 + 31 * t), int(220 - 110 * t), 25, 190]
    else:
        t = min((p - 0.55) / 0.45, 1.0)
        return [255, int(110 * (1.0 - t)), 20, 220]

rows = []
for i, h_code in enumerate(h3_list):
    lat, lon = float(coords[i, 0]), float(coords[i, 1])
    prob = float(pred_res["prob_hybrid"][i])
    p_low = float(pred_res["p_low"][i])
    p_high = float(pred_res["p_high"][i])
    alpha_val = float(pred_res["alpha"][i])
    risk_cat = (
        "Критический (≥70%)" if prob >= 0.70 else
        "Высокий (50–70%)" if prob >= 0.50 else
        "Умеренный (25–50%)" if prob >= 0.25 else
        "Низкий (<25%)"
    )
    rows.append({
        "h3_index": h_code,
        "lat": round(lat, 3),
        "lon": round(lon, 3),
        "Уровень опасности": risk_cat,
        "Вероятность пожара": round(prob, 4),
        "95% интервал (низ)": round(p_low, 4),
        "95% интервал (верх)": round(p_high, 4),
        "Вес доверия СДУ α(t)": round(alpha_val, 3),
        "Режим онтологии": pred_res["regimes"][i],
        "Темп. (°C)": round(float(raw_tensors[i, -1, 0]), 1),
        "Влажн. (%)": round(float(raw_tensors[i, -1, 1]), 1),
        "VPD (кПа)": round(float(raw_tensors[i, -1, 6]), 2),
        "Нестеров": round(float(raw_tensors[i, -1, 7]), 2),
        "FWI": round(float(raw_tensors[i, -1, 9]), 2),
        "color": prob_to_rgba(prob),
        "elevation": float(prob * 250000 + 4000) if extrude_3d else 1000.0,
    })

df_world = pd.DataFrame(rows).sort_values("Вероятность пожара", ascending=False).reset_index(drop=True)

if "nosql_logged" not in st.session_state:
    now_iso = datetime.now(timezone.utc).isoformat()
    pred_docs = [
        {
            "h3_index": r["h3_index"],
            "timestamp": now_iso,
            "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
            "hybrid_output": {
                "probability": r["Вероятность пожара"],
                "conformal_95": [r["95% интервал (низ)"], r["95% интервал (верх)"]],
                "alpha_sde_trust": r["Вес доверия СДУ α(t)"],
                "ontology_regime": r["Режим онтологии"],
            },
        }
        for _, r in df_world.head(300).iterrows()
    ]
    nosql_store.save_documents("hybrid_risk_predictions", pred_docs, overwrite=True)
    nosql_store.save_documents("etl_pipeline_logs", [{
        "event": "PLANETARY_HYBRID_RUN",
        "timestamp": now_iso,
        "land_hexagons": N,
        "open_meteo_online": meteo_online,
        "real_nasa_fires_count": len(df_real_fires),
        "noaa_soi": noaa_doc["latest_value"],
    }])
    st.session_state["nosql_logged"] = True

c1, c2, c3, c4 = st.columns(4)
crit_cnt = int((df_world["Вероятность пожара"] >= 0.70).sum())
high_cnt = int(((df_world["Вероятность пожара"] >= 0.50) & (df_world["Вероятность пожара"] < 0.70)).sum())
c1.metric("Суша Земли (Uber H3 res=3)", f"{N} гексагонов", "Покрытие всех континентов")
c2.metric("Зоны критического риска (≥70%)", f"{crit_cnt} ячеек", f"Высокий (50–70%): {high_cnt}")
c3.metric("Реальные пожары (NASA EONET)", f"{len(df_real_fires)} очагов", f"NOAA SOI: {noaa_doc['latest_value']}")
c4.metric("Средний вес α(t) по планете", f"{df_world['Вес доверия СДУ α(t)'].mean():.3f}", "Баланс Физика СДУ ↔ НСДУ")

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
