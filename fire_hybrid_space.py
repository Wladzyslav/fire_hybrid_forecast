import math
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchsde

from nosql_etl import h3_to_latlon, get_h3_neighbors

# ==============================================================================
# 1. ГЕОДЕЗИЯ И ФИЗИЧЕСКИЕ ИНДЕКСЫ ПОЖАРНОЙ ОПАСНОСТИ
# ==============================================================================
def haversine_km_and_bearing(lat1: float, lon1: float, lat2: float, lon2: float):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    dist_km = 2.0 * R * math.atan2(math.sqrt(a), math.sqrt(max(1.0 - a, 0.0)))

    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    bearing = math.atan2(y, x) % (2.0 * math.pi)
    return dist_km, bearing

def compute_vpd_kpa(temp_c: np.ndarray, rel_humidity: np.ndarray) -> np.ndarray:
    rh = np.clip(rel_humidity, 1.0, 100.0)
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * (rh / 100.0)
    return np.maximum(es - ea, 0.0)

def compute_nesterov_index(temp_c: np.ndarray, rel_humidity: np.ndarray, precip_mm: np.ndarray) -> np.ndarray:
    n = len(temp_c)
    nesterov = np.zeros(n, dtype=np.float32)
    rh = np.clip(rel_humidity, 1.0, 100.0)
    gamma_m = (17.27 * temp_c) / (237.7 + temp_c) + np.log(rh / 100.0)
    dew_point = (237.7 * gamma_m) / (17.27 - gamma_m)

    acc = 0.0
    for t in range(n):
        if precip_mm[t] >= 3.0:
            acc = 0.0
        elif temp_c[t] > 0.0:
            acc += temp_c[t] * max(temp_c[t] - dew_point[t], 0.0)
        nesterov[t] = acc
    return nesterov

def build_hex_feature_tensor(temp: np.ndarray, rh: np.ndarray, precip: np.ndarray,
                             wind_spd: np.ndarray, wind_dir_deg: np.ndarray) -> np.ndarray:
    """Формирует матрицу 10 физико-метеорологических предикторов (seq_len, 10) для гексагона H3."""
    wind_rad = np.deg2rad(wind_dir_deg)
    vpd = compute_vpd_kpa(temp, rh)
    nesterov = compute_nesterov_index(temp, rh, precip) / 1000.0
    phi_w = np.clip(0.015 * ((np.maximum(wind_spd, 0.0) * 196.85) ** 1.15), 0.0, 25.0)
    wind_u = wind_spd * np.sin(wind_rad)
    wind_v = wind_spd * np.cos(wind_rad)
    fwi_proxy = (vpd * (1.0 + 0.15 * wind_spd)) / (1.0 + 0.5 * precip)

    return np.column_stack([
        temp, rh, precip, wind_spd, wind_u, wind_v, vpd, nesterov, phi_w, fwi_proxy
    ]).astype(np.float32)

class H3AnisotropicGraph:
    """Строит направленный граф смежности гексагонов Uber H3 с учётом ветровой адвекции."""
    def __init__(self, k_ring: int = 1, advection_strength: float = 0.70, sigma_dist_km: float = 65.0):
        self.k_ring = k_ring
        self.advection_strength = advection_strength
        self.sigma_dist_km = sigma_dist_km

    def build_matrices(self, h3_list: list, wind_speed: np.ndarray, wind_dir_deg: np.ndarray):
        N = len(h3_list)
        h3_to_idx = {code: idx for idx, code in enumerate(h3_list)}
        coords = [h3_to_latlon(code) for code in h3_list]

        W_iso = np.zeros((N, N), dtype=np.float32)
        W_adv = np.eye(N, dtype=np.float32)

        for i, h_src in enumerate(h3_list):
            lat1, lon1 = coords[i]
            flow_angle = math.radians((wind_dir_deg[i] + 180.0) % 360.0)
            u_spd = max(float(wind_speed[i]), 0.0)

            for h_dst in get_h3_neighbors(h_src, k=self.k_ring):
                if h_dst == h_src or h_dst not in h3_to_idx:
                    continue
                j = h3_to_idx[h_dst]
                lat2, lon2 = coords[j]
                dist_km, bearing_ij = haversine_km_and_bearing(lat1, lon1, lat2, lon2)

                w_sp = math.exp(-(dist_km ** 2) / (2.0 * (self.sigma_dist_km ** 2)))
                W_iso[i, j] = w_sp

                cos_align = math.cos(flow_angle - bearing_ij)
                adv = math.exp(self.advection_strength * (u_spd / 10.0) * cos_align)
                W_adv[i, j] = w_sp * adv

        W_iso = 0.5 * (W_iso + W_iso.T)
        laplacian_iso = np.diag(np.sum(W_iso, axis=1)) - W_iso
        adj_adv = W_adv / (np.sum(W_adv, axis=1, keepdims=True) + 1e-8)
        return adj_adv, laplacian_iso
# ==============================================================================
# 2. ГИБРИДНОЕ ИНТЕЛЛЕКТУАЛЬНОЕ ПРОСТРАНСТВО ПОЖАРНЫХ РЕЖИМОВ (ОНТОЛОГИЯ ЛИНА)
# ==============================================================================
class WildfireOntologySpace:
    """
    Перенос трёхуровневого интеллектуального пространства на задачу лесных пожаров:
    - Уровень 1 (Онтология): таксономия режимов ландшафта с вычислением метрики Лина (Sim_Lin).
    - Уровень 2 (Векторный): косинусное сходство вектора состояния ячейки H3 [T, RH, VPD, Нестеров, FWI].
    - Уровень 3 (Интеграция): расчёт динамического веса доверия alpha_i(t) к физическому СДУ.
    """
    def __init__(self, onto_weight: float = 0.45, beta: float = 6.5, gamma: float = 0.50):
        self.onto_weight = onto_weight
        self.beta = beta
        self.gamma = gamma
        self.graph = self._build_fire_taxonomy()
        self.ic_scores = self._compute_ic()

        # Эталонные векторы режимов в стандартизированном пространстве [Temp, -RH, VPD, Nesterov, FWI]
        self.prototypes = {
            "WetMonsoon (Влажный)":           np.array([-0.80, -0.90, -0.85, -0.80, -0.85]),
            "ModerateCalm (Умеренный)":       np.array([ 0.05, -0.10, -0.15, -0.20, -0.15]),
            "DroughtAccum (Накопл. засуха)":  np.array([ 0.95,  0.85,  0.90,  1.10,  0.80]),
            "WindShock (Штормовой скачок)":   np.array([ 1.25,  1.20,  1.40,  1.30,  1.65]),
        }
        # Априорное доверие физико-стохастическому СДУ в каждом режиме:
        # В спокойной и влажной среде работает физика (0.85-0.92), при штормовой засухе — нейросеть (0.15)
        self.sde_trust = {
            "WetMonsoon (Влажный)":           0.92,
            "ModerateCalm (Умеренный)":       0.78,
            "DroughtAccum (Накопл. засуха)":  0.42,
            "WindShock (Штормовой скачок)":   0.15,
        }

    def _build_fire_taxonomy(self):
        G = nx.DiGraph()
        G.add_edges_from([
            ("WildfireRegime", "SubCriticalRegime"),
            ("WildfireRegime", "CriticalRegime"),
            ("SubCriticalRegime", "WetMonsoon (Влажный)"),
            ("SubCriticalRegime", "ModerateCalm (Умеренный)"),
            ("CriticalRegime", "DroughtAccum (Накопл. засуха)"),
            ("CriticalRegime", "WindShock (Штормовой скачок)"),
        ])
        return G

    def _compute_ic(self):
        leaves = [n for n in self.graph.nodes if self.graph.out_degree(n) == 0]
        total = len(leaves)
        ic = {}
        for node in self.graph.nodes:
            desc = nx.descendants(self.graph, node) | {node}
            n_l = len([d for d in desc if d in leaves])
            ic[node] = -np.log(max(n_l / total, 1e-5)) + 0.1
        return ic

    def lin_similarity(self, c1: str, c2: str) -> float:
        if c1 == c2:
            return 1.0
        anc1 = nx.ancestors(self.graph, c1) | {c1}
        anc2 = nx.ancestors(self.graph, c2) | {c2}
        lcs = max(anc1 & anc2, key=lambda n: self.ic_scores[n])
        denom = self.ic_scores[c1] + self.ic_scores[c2]
        return (2.0 * self.ic_scores[lcs]) / denom if denom > 0 else 0.0

    def compute_spatial_alpha(self, last_step_scaled: np.ndarray):
        """
        Вычисляет вектор коэффициентов доверия alpha_i(t) длины N для всех гексагонов планеты.
        last_step_scaled: (N, 10) стандартизированные признаки последнего дня.
        """
        # Извлекаем 5 ключевых координат состояния: [Temp, -RH, VPD, Nesterov, FWI]
        state_vecs = np.column_stack([
            last_step_scaled[:, 0],
            -last_step_scaled[:, 1],
            last_step_scaled[:, 6],
            last_step_scaled[:, 7],
            last_step_scaled[:, 9],
        ])

        N = len(state_vecs)
        alphas = np.zeros(N, dtype=np.float32)
        active_regimes = []

        for i, x in enumerate(state_vecs):
            norm_x = np.linalg.norm(x) + 1e-8
            vec_scores = {}
            for name, proto in self.prototypes.items():
                cos_sim = np.dot(x, proto) / (norm_x * np.linalg.norm(proto))
                vec_scores[name] = 0.5 * (cos_sim + 1.0)

            dom_node = max(vec_scores, key=vec_scores.get)
            active_regimes.append(dom_node)

            w_trust = 0.0
            tot_score = 0.0
            for name in self.prototypes:
                sim_onto = self.lin_similarity(dom_node, name)
                h_score = self.onto_weight * sim_onto + (1.0 - self.onto_weight) * vec_scores[name]
                w_trust += self.sde_trust[name] * h_score
                tot_score += h_score

            avg_trust = w_trust / (tot_score + 1e-8)
            alphas[i] = 1.0 / (1.0 + np.exp(-self.beta * (avg_trust - self.gamma)))

        return alphas, active_regimes

def quantile_normalize_probs(raw_scores: np.ndarray, ref_scores: np.ndarray) -> np.ndarray:
    """Адаптивная квантильная нормализация (Лемма 1) для согласования шкал СДУ и нейросети."""
    N = len(ref_scores)
    ranks = np.array([np.sum(ref_scores <= val) for val in raw_scores]) / (N + 1.0)
    ranks = np.clip(ranks, 0.001, 0.999)
    return np.quantile(ref_scores, ranks)
# ==============================================================================
# 3. СИМВОЛЬНО-ФИЗИЧЕСКИЙ СДУ-КОНТУР И НЕЙРОННЫЙ СДУ-ГРАФ (TORCHSDE)
# ==============================================================================
def symbolic_physical_sde_risk(raw_tensors: np.ndarray, adj_adv: np.ndarray, n_mc: int = 40) -> tuple:
    """
    Символьный контур: стохастическое дифференциальное уравнение потенциала возгорания
    dH_t = kappa * (H_eq(VPD, FWI) - H_t) dt + xi * sqrt(H_t) dW_t + ветровая адвекция.
    Возвращает среднюю физическую вероятность и её стохастическое стандартное отклонение.
    """
    N = raw_tensors.shape[0]
    vpd_last = raw_tensors[:, -1, 6]
    nest_last = raw_tensors[:, -1, 7]
    fwi_last = raw_tensors[:, -1, 9]

    # Равновесный физический потенциал возгорания
    h_eq = 0.50 * vpd_last + 0.30 * nest_last + 0.35 * fwi_last
    h_spatial = 0.70 * h_eq + 0.30 * (adj_adv @ h_eq)

    # Стохастическая диффузия по методу Эйлера-Маруямы
    dt = 0.05
    noise = np.random.randn(n_mc, N) * np.sqrt(dt) * (0.25 + 0.12 * np.sqrt(np.maximum(h_spatial, 0.0)))
    mc_h = np.maximum(h_spatial[None, :] + noise, 0.0)

    # Перевод физического потенциала в вероятность [0, 1]
    mc_probs = 1.0 / (1.0 + np.exp(-1.15 * (mc_h - 1.85)))
    return np.mean(mc_probs, axis=0), np.std(mc_probs, axis=0)

class LatentDrift(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + 1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t, y):
        return self.net(torch.cat([y, t.expand(y.size(0), 1)], dim=-1))

class LatentDiffusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + 1, dim), nn.SiLU(), nn.Linear(dim, dim), nn.Softplus())

    def forward(self, t, y):
        return self.net(torch.cat([y, t.expand(y.size(0), 1)], dim=-1)) * 0.25

class H3LatentNSDE(torchsde.SDEIto):
    def __init__(self, dim: int):
        super().__init__(noise_type="diagonal")
        self.drift = LatentDrift(dim)
        self.diffusion = LatentDiffusion(dim)

    def f(self, t, y):
        return self.drift(t, y)

    def g(self, t, y):
        return self.diffusion(t, y)

class H3SpatialNeuralSDE(nn.Module):
    """
    Векторно-нейросетевой контур:
    1) 1D-CNN + BiGRU + Temporal Attention (14-дневная метеоистория).
    2) Anisotropic H3 Graph Layer (ветровая адвекция по гексагонам).
    3) Непрерывная эволюция латентного состояния через Neural SDE (torchsde).
    """
    def __init__(self, in_features: int = 10, hidden_dim: int = 40, dropout_p: float = 0.20):
        super().__init__()
        self.conv = nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.attn_w = nn.Linear(hidden_dim, 1)

        self.gcn_self = nn.Linear(hidden_dim, hidden_dim)
        self.gcn_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout_p)

        self.nsde = H3LatentNSDE(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq: torch.Tensor, adj_adv: torch.Tensor):
        # x_seq: (N, T, F)
        h = F.silu(self.bn(self.conv(x_seq.transpose(1, 2)))).transpose(1, 2)
        gru_out, _ = self.gru(h)
        weights = torch.softmax(self.attn_w(gru_out), dim=1)  # (N, T, 1)
        h_temp = torch.sum(gru_out * weights, dim=1)          # (N, H)

        # Пространственная агрегация по графу H3
        h_graph = self.norm(h_temp + self.drop(F.silu(self.gcn_self(h_temp) + torch.matmul(adj_adv, self.gcn_neigh(h_temp)))))

        # Эволюция через НСДУ на интервале [0, 0.1]
        t_span = torch.tensor([0.0, 0.1], device=x_seq.device)
        h_sde = torchsde.sdeint(self.nsde, h_graph, t_span, method="euler")[-1]

        logits = self.classifier(h_sde).squeeze(-1)
        return logits, weights.squeeze(-1)
# ==============================================================================
# 4. ПОЛНЫЙ ГИБРИДНЫЙ ДВИЖОК (ИНТЕГРАЦИЯ СДУ + НСДУ + ОНТОЛОГИЯ + CONFORMAL)
# ==============================================================================
class HybridWildfireSpaceEngine:
    """
    Объединяет символьный СДУ-контур и нейросетевой H3SpatialNeuralSDE
    в едином гибридном интеллектуальном пространстве с конформной калибровкой интервалов.
    """
    def __init__(self, nn_model: H3SpatialNeuralSDE, onto_space: WildfireOntologySpace, q_hat: float = 0.11):
        self.nn_model = nn_model
        self.onto_space = onto_space
        self.q_hat = q_hat
        self.ref_sde_dist = None
        self.ref_dl_dist = None

    def set_reference_distributions(self, sde_train_probs: np.ndarray, dl_train_probs: np.ndarray):
        self.ref_sde_dist = sde_train_probs
        self.ref_dl_dist = dl_train_probs

    @torch.no_grad()
    def predict_global_risk(self, raw_tensors: np.ndarray, scaled_tensors: np.ndarray,
                            adj_adv: np.ndarray, n_mc_nn: int = 16) -> dict:
        # 1. Символьно-физический СДУ-контур
        p_sde, std_sde = symbolic_physical_sde_risk(raw_tensors, adj_adv, n_mc=40)

        # 2. Векторно-нейросетевой графовый НСДУ-контур (ансамбль Монте-Карло + MC-Dropout)
        self.nn_model.train()
        for m in self.nn_model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                m.eval()

        x_t = torch.tensor(scaled_tensors, dtype=torch.float32)
        adj_t = torch.tensor(adj_adv, dtype=torch.float32)

        mc_probs, mc_attn = [], []
        for _ in range(n_mc_nn):
            logits, attn = self.nn_model(x_t, adj_t)
            mc_probs.append(torch.sigmoid(logits).cpu().numpy())
            mc_attn.append(attn.cpu().numpy())

        self.nn_model.eval()
        mc_probs = np.array(mc_probs)
        p_dl = np.mean(mc_probs, axis=0)
        std_dl = np.std(mc_probs, axis=0)
        mean_attn = np.mean(np.array(mc_attn), axis=0)

        # 3. Адаптивная квантильная нормализация шкал
        if self.ref_sde_dist is not None and self.ref_dl_dist is not None:
            p_sde_norm = quantile_normalize_probs(p_sde, self.ref_sde_dist)
            p_dl_norm = quantile_normalize_probs(p_dl, self.ref_dl_dist)
        else:
            p_sde_norm, p_dl_norm = p_sde, p_dl

        # 4. Онтологический переключатель режимов alpha_i(t)
        alphas, regimes = self.onto_space.compute_spatial_alpha(scaled_tensors[:, -1, :])

        # Итоговая гибридная вероятность возгорания
        p_hybrid = alphas * p_sde_norm + (1.0 - alphas) * p_dl_norm
        p_hybrid = np.clip(p_hybrid, 0.0, 1.0)

        # Адаптивный 95% конформный доверительный интервал (расширяется при падении alpha_i(t) в режиме штормовой засухи)
        regime_boost = 1.0 + 1.25 * (1.0 - alphas)
        total_std = (alphas * std_sde + (1.0 - alphas) * std_dl) * regime_boost
        half_width = np.maximum(self.q_hat, 1.96 * total_std)

        p_low = np.clip(p_hybrid - half_width, 0.0, 1.0)
        p_high = np.clip(p_hybrid + half_width, 0.0, 1.0)

        return {
            "prob_hybrid": p_hybrid,
            "prob_sde": p_sde,
            "prob_dl": p_dl,
            "p_low": p_low,
            "p_high": p_high,
            "alpha": alphas,
            "regimes": regimes,
            "epistemic_std": std_dl,
            "time_attn": mean_attn,
        }

    def explain_hexagon(self, scaled_tensors: np.ndarray, adj_adv: np.ndarray, node_idx: int) -> np.ndarray:
        """Градиентная важность физико-метеорологических предикторов (XAI) для выбранного гексагона."""
        self.nn_model.eval()
        x_in = torch.tensor(scaled_tensors, dtype=torch.float32, requires_grad=True)
        adj_t = torch.tensor(adj_adv, dtype=torch.float32)
        logits, _ = self.nn_model(x_in, adj_t)
        torch.sigmoid(logits[node_idx]).backward()

        grads = x_in.grad[node_idx].detach().cpu().numpy()
        vals = x_in[node_idx].detach().cpu().numpy()
        imp = np.mean(np.abs(grads * vals), axis=0)
        return imp / (np.sum(imp) + 1e-8)




