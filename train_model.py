import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss

from nosql_etl import generate_global_land_h3_grid, h3_to_latlon
from fire_hybrid_space import (
    build_hex_feature_tensor,
    H3AnisotropicGraph,
    WildfireOntologySpace,
    H3SpatialNeuralSDE,
    HybridWildfireSpaceEngine,
    symbolic_physical_sde_risk,
)

# ==============================================================================
# 1. БАЗОВЫЙ PYTORCH MLP (ИСХОДНАЯ МОДЕЛЬ ИЗ РЕПОЗИТОРИЯ ДЛЯ СРАВНЕНИЯ)
# ==============================================================================
class BaselineFireMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# ==============================================================================
# 2. ПОСТРОЕНИЕ ПЛАНЕТАРНОГО ПРОСТРАНСТВЕННО-ВРЕМЕННОГО ДАТАСЕТА (GLOBAL H3 RES=3)
# ==============================================================================
def build_global_planet_dataset(n_snapshots: int = 40, seq_len: int = 14, h3_res: int = 3, seed: int = 42):
    """
    Генерирует глобальные пространственно-временные срезы по всем материкам планеты
    с учётом широтной зональности, противоположных сезонов полушарий, пассатов/западного переноса
    и каскадных пожарных скачков (Hawkes / Jump-Diffusion).
    """
    np.random.seed(seed)
    h3_list = generate_global_land_h3_grid(h3_res=h3_res)
    N = len(h3_list)
    coords = np.array([h3_to_latlon(h) for h in h3_list], dtype=np.float32)
    lats = coords[:, 0]
    lons = coords[:, 1]

    graph_builder = H3AnisotropicGraph(k_ring=1, advection_strength=0.70, sigma_dist_km=65.0)

    X_snaps, Y_snaps, Adj_snaps, Lap_snaps = [], [], [], []

    for snap in range(n_snapshots):
        season_angle = 2.0 * np.pi * (snap / n_snapshots)
        hemisphere_sign = np.where(lats >= 0, 1.0, -1.0)
        seasonal_wave = hemisphere_sign * np.sin(season_angle)

        # Климатический фон по широтам (векторы длины N)
        base_temp = 29.0 - 0.38 * np.abs(lats) + 11.0 * seasonal_wave
        base_rh = 62.0 - 15.0 * seasonal_wave + 0.12 * np.abs(lats)

        # Глобальная роза ветров
        wind_dir_now = (np.where(np.abs(lats) < 30.0, 75.0, 255.0) + np.random.normal(0, 22.0, N)) % 360.0
        wind_spd_now = np.clip(np.random.gamma(2.4, 2.2, N), 0.5, 19.0)

        adj_adv, lap_iso = graph_builder.build_matrices(h3_list, wind_spd_now, wind_dir_now)

        node_tensors = np.zeros((N, seq_len, 10), dtype=np.float32)
        local_hazard = np.zeros(N, dtype=np.float32)

        # Пространственно-коррелированные волны засухи и тепловые скачки
        spatial_wave = (
            5.5 * np.sin(np.deg2rad(lats * 3.0 + snap * 14.0)) * np.cos(np.deg2rad(lons * 2.0 - snap * 9.0))
            + np.random.normal(0, 2.4, N)
        )

        for i in range(N):
            dw = spatial_wave[i]
            t_seq = base_temp[i] + dw + np.cumsum(np.random.normal(0.03, 0.7, seq_len))
            rh_seq = np.clip(base_rh[i] - 1.7 * dw - np.cumsum(np.random.normal(0.05, 1.8, seq_len)), 10.0, 98.0)
            p_seq = np.where(np.random.rand(seq_len) < (0.30 if dw < -1.0 else 0.06), np.random.exponential(5.0, seq_len), 0.0)
            w_seq = np.clip(wind_spd_now[i] + np.random.normal(0.0, 1.4, seq_len), 0.5, 22.0)
            d_seq = (wind_dir_now[i] + np.random.normal(0, 12.0, seq_len)) % 360.0

            tens = build_hex_feature_tensor(t_seq, rh_seq, p_seq, w_seq, d_seq)
            node_tensors[i] = tens
            local_hazard[i] = 0.55 * tens[-1, 6] + 0.35 * tens[-1, 7] + 0.30 * tens[-1, 9]

        # Ветровой перенос пожарной опасности по графу H3 + нелинейный скачок при штормовой засухе
        spatial_hazard = adj_adv @ local_hazard
        shock_term = np.where((node_tensors[:, -1, 6] > 2.2) & (wind_spd_now > 7.5), 1.35, 0.0)
        total_hazard = 0.62 * local_hazard + 0.38 * spatial_hazard + shock_term

        logits_true = 1.45 * (total_hazard - np.percentile(total_hazard, 80)) + np.random.normal(0, 0.35, N)
        probs_true = 1.0 / (1.0 + np.exp(-logits_true))
        y_snap = (np.random.rand(N) < probs_true).astype(np.float32)

        X_snaps.append(node_tensors)
        Y_snaps.append(y_snap)
        Adj_snaps.append(adj_adv)
        Lap_snaps.append(lap_iso)

    return {
        "h3_list": h3_list,
        "X": np.array(X_snaps, dtype=np.float32),       # (S, N, T, 10)
        "Y": np.array(Y_snaps, dtype=np.float32),       # (S, N)
        "Adj": np.array(Adj_snaps, dtype=np.float32),   # (S, N, N)
        "Lap": np.array(Lap_snaps, dtype=np.float32),   # (S, N, N)
    }
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)

def evaluate_model_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "Модель": name,
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "F1-score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Brier Score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ECE (Калибровка)": round(compute_ece(y_true, y_prob), 4),
    }

def train_and_benchmark():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("1. Построение планетарного графа суши Земли Uber H3 (res=3)...")
    data = build_global_planet_dataset(n_snapshots=40, seq_len=14, h3_res=3, seed=42)
    X_all, Y_all, Adj_all, Lap_all = data["X"], data["Y"], data["Adj"], data["Lap"]
    S, N, T, F_dim = X_all.shape

    tr_end = int(S * 0.70)
    val_end = int(S * 0.85)

    scaler = StandardScaler()
    scaler.fit(X_all[:tr_end].reshape(-1, F_dim))
    X_scaled = scaler.transform(X_all.reshape(-1, F_dim)).reshape(S, N, T, F_dim).astype(np.float32)

    # 2. Обучение векторно-нейросетевого контура H3SpatialNeuralSDE с графовой регуляризацией
    print("2. Обучение графового нейронного СДУ (H3SpatialNeuralSDE)...")
    nn_model = H3SpatialNeuralSDE(in_features=F_dim, hidden_dim=40, dropout_p=0.20).to(device)
    optimizer = optim.AdamW(nn_model.parameters(), lr=3e-3, weight_decay=1e-4)
    bce_fn = nn.BCEWithLogitsLoss()

    for epoch in range(25):
        nn_model.train()
        perm = np.random.permutation(tr_end)
        for s_idx in perm:
            x_t = torch.tensor(X_scaled[s_idx], device=device)
            y_t = torch.tensor(Y_all[s_idx], device=device)
            adj_t = torch.tensor(Adj_all[s_idx], device=device)
            lap_t = torch.tensor(Lap_all[s_idx], device=device)

            optimizer.zero_grad()
            logits, _ = nn_model(x_t, adj_t)
            probs = torch.sigmoid(logits).unsqueeze(1)
            # Составной лосс: BCE + энергия Дирихле на графе H3 (пространственная гладкость)
            dirichlet = torch.matmul(torch.matmul(probs.t(), lap_t), probs).squeeze() / (N + 1e-8)
            loss = bce_fn(logits, y_t) + 0.05 * dirichlet
            loss.backward()
            optimizer.step()

    # 3. Сбор эталонных распределений на обучающей выборке для квантильной нормализации (Лемма 1)
    print("3. Калибровка квантильной нормализации и онтологического пространства...")
    nn_model.eval()
    sde_train_probs, dl_train_probs = [], []
    with torch.no_grad():
        for s_idx in range(tr_end):
            p_sde_s, _ = symbolic_physical_sde_risk(X_all[s_idx], Adj_all[s_idx], n_mc=20)
            logits_s, _ = nn_model(torch.tensor(X_scaled[s_idx], device=device), torch.tensor(Adj_all[s_idx], device=device))
            p_dl_s = torch.sigmoid(logits_s).cpu().numpy()
            sde_train_probs.append(p_sde_s)
            dl_train_probs.append(p_dl_s)

    ref_sde = np.concatenate(sde_train_probs)
    ref_dl = np.concatenate(dl_train_probs)

    onto_space = WildfireOntologySpace(onto_weight=0.45, beta=6.5, gamma=0.50)
    hybrid_engine = HybridWildfireSpaceEngine(nn_model=nn_model.cpu(), onto_space=onto_space, q_hat=0.11)
    hybrid_engine.set_reference_distributions(ref_sde, ref_dl)

    # 4. Split Conformal Calibration на валидационной выборке
    cal_scores = []
    for s_idx in range(tr_end, val_end):
        res_v = hybrid_engine.predict_global_risk(X_all[s_idx], X_scaled[s_idx], Adj_all[s_idx], n_mc_nn=12)
        cal_scores.extend(np.abs(Y_all[s_idx] - res_v["prob_hybrid"]))
    q_hat = float(np.quantile(cal_scores, 0.95))
    hybrid_engine.q_hat = q_hat
    print(f"   Квантиль конформной калибровки q_hat (95%): {q_hat:.4f}")
    # 5. Инференс на тестовой выборке (изолированный СДУ, изолированный НСДУ и полная Гибридная модель)
    y_test_l, p_sde_l, p_dl_l, p_hyb_l, cov_l, alpha_l = [], [], [], [], [], []
    for s_idx in range(val_end, S):
        res_te = hybrid_engine.predict_global_risk(X_all[s_idx], X_scaled[s_idx], Adj_all[s_idx], n_mc_nn=15)
        y_s = Y_all[s_idx]
        y_test_l.append(y_s)
        p_sde_l.append(res_te["prob_sde"])
        p_dl_l.append(res_te["prob_dl"])
        p_hyb_l.append(res_te["prob_hybrid"])
        alpha_l.append(res_te["alpha"])
        cov_l.append((y_s >= res_te["p_low"]) & (y_s <= res_te["p_high"]))

    y_test = np.concatenate(y_test_l)
    p_sde_test = np.concatenate(p_sde_l)
    p_dl_test = np.concatenate(p_dl_l)
    p_hyb_test = np.concatenate(p_hyb_l)
    empirical_cov = float(np.mean(np.concatenate(cov_l)) * 100.0)
    mean_alpha = float(np.mean(np.concatenate(alpha_l)))

    # 6. Обучение и оценка табличных моделей сравнения (Нестеров, PyTorch MLP, Random Forest, GBDT)
    X_tab_tr = X_scaled[:tr_end, :, -1, :].reshape(-1, F_dim)
    y_tab_tr = Y_all[:tr_end].reshape(-1)
    X_tab_te = X_scaled[val_end:, :, -1, :].reshape(-1, F_dim)

    nest_raw = X_all[val_end:, :, -1, 7].reshape(-1)
    p_nesterov = 1.0 / (1.0 + np.exp(-0.85 * (nest_raw - np.median(X_all[:tr_end, :, -1, 7]))))

    mlp = BaselineFireMLP(F_dim)
    opt_m = optim.Adam(mlp.parameters(), lr=3e-3)
    X_m_tr = torch.tensor(X_tab_tr)
    y_m_tr = torch.tensor(y_tab_tr)
    for _ in range(50):
        mlp.train()
        opt_m.zero_grad()
        loss_m = bce_fn(mlp(X_m_tr), y_m_tr)
        loss_m.backward()
        opt_m.step()
    mlp.eval()
    with torch.no_grad():
        p_mlp = torch.sigmoid(mlp(torch.tensor(X_tab_te))).numpy()

    rf = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_tab_tr, y_tab_tr)
    p_rf = rf.predict_proba(X_tab_te)[:, 1]

    gbdt = HistGradientBoostingClassifier(max_iter=120, max_depth=6, random_state=42)
    gbdt.fit(X_tab_tr, y_tab_tr)
    p_gbdt = gbdt.predict_proba(X_tab_te)[:, 1]

    # 7. Формирование таблицы бенчмарка
    benchmark_rows = [
        evaluate_model_metrics("Индекс Нестерова (Физический бейзлайн)", y_test, p_nesterov),
        evaluate_model_metrics("PyTorch MLP (Базовая версия v1.0)", y_test, p_mlp),
        evaluate_model_metrics("Random Forest", y_test, p_rf),
        evaluate_model_metrics("Gradient Boosting (GBDT)", y_test, p_gbdt),
        evaluate_model_metrics("Символьный СДУ (Изолированный)", y_test, p_sde_test),
        evaluate_model_metrics("H3-Neural SDE (Изолированный)", y_test, p_dl_test),
        evaluate_model_metrics("Гибридная модель ИП (СДУ + НСДУ + Онтология)", y_test, p_hyb_test),
    ]

    df_bench = pd.DataFrame(benchmark_rows)
    print("\n=== ГЛОБАЛЬНЫЙ БЕНЧМАРК МОДЕЛЕЙ НА СЕТКЕ UBER H3 (RES=3) ===")
    print(df_bench.to_string(index=False))
    print(f"Покрытие 95% конформного интервала: {empirical_cov:.2f}% | Средний вес α(t): {mean_alpha:.3f}")

    # 8. Сохранение весов и эталонных распределений
    torch.save({
        "model_version": "H3-HYBRID-SPACE-v4",
        "nn_state_dict": nn_model.state_dict(),
        "in_features": F_dim,
        "hidden_dim": 40,
        "dropout_p": 0.20,
        "q_hat": q_hat,
        "ref_sde": ref_sde,
        "ref_dl": ref_dl,
    }, "st_fire_model.pth")

    joblib.dump(scaler, "st_scalers.pkl")

    with open("benchmark.json", "w", encoding="utf-8") as f:
        json.dump({
            "metrics": benchmark_rows,
            "conformal_q_hat": round(q_hat, 4),
            "empirical_coverage_95": round(empirical_cov, 2),
            "mean_alpha": round(mean_alpha, 3),
            "n_hexagons": N,
            "seq_len": T,
        }, f, ensure_ascii=False, indent=2)

    print("\nАртефакты успешно сохранены: st_fire_model.pth, st_scalers.pkl, benchmark.json")

if __name__ == "__main__":
    train_and_benchmark()
