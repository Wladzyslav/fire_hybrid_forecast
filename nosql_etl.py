import os
import json
import io
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import h3

try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False

try:
    from pymongo import MongoClient, GEOSPHERE
    PYMONGO_AVAILABLE = True
except ImportError:
    PYMONGO_AVAILABLE = False

def _get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key, "")
    if not val and STREAMLIT_AVAILABLE:
        try:
            val = st.secrets.get(key, "")
        except Exception:
            val = ""
    return val or default

# ==============================================================================
# 1. СОВМЕСТИМОСТЬ С UBER H3 (v3 и v4+) И ГЕНЕРАЦИЯ ГЛОБАЛЬНОЙ СЕТКИ СУШИ
# ==============================================================================
def h3_to_latlon(h3_index: str):
    if hasattr(h3, "cell_to_latlng"):
        return h3.cell_to_latlng(h3_index)
    return h3.h3_to_geo(h3_index)

def latlon_to_h3(lat: float, lon: float, res: int = 3) -> str:
    if hasattr(h3, "latlng_to_cell"):
        return h3.latlng_to_cell(lat, lon, res)
    return h3.geo_to_h3(lat, lon, res)

def get_h3_neighbors(h3_index: str, k: int = 1) -> list:
    if hasattr(h3, "grid_disk"):
        return list(h3.grid_disk(h3_index, k))
    return list(h3.k_ring(h3_index, k))

def _is_continent_point(lat: float, lon: float) -> bool:
    """Аналитическая маска основных континентальных массивов Земли."""
    if 15.0 <= lat <= 70.0 and -165.0 <= lon <= -55.0:
        if lat < 30.0 and lon < -105.0:
            return False
        if lat < 25.0 and lon > -80.0:
            return False
        return True
    if -54.0 <= lat <= 12.0 and -81.0 <= lon <= -35.0:
        if lat < -20.0 and lon < -75.0:
            return False
        if lat < -25.0 and lon > -52.0:
            return False
        return True
    if 36.0 <= lat <= 71.0 and -9.5 <= lon <= 60.0:
        return True
    if -34.5 <= lat <= 36.5 and -17.0 <= lon <= 51.0:
        if lat > 15.0 and lon > 42.0:
            return False
        if lat < -10.0 and (lon < 12.0 or lon > 40.5):
            return False
        return True
    if 5.0 <= lat <= 73.0 and 60.0 <= lon <= 175.0:
        if lat < 22.0 and (60.0 <= lon <= 72.0 or 86.0 <= lon <= 93.0):
            return False
        return True
    if -8.0 <= lat <= 6.0 and 96.0 <= lon <= 140.0:
        return True
    if -39.0 <= lat <= -11.5 and 113.5 <= lon <= 153.5:
        return True
    return False

def generate_global_land_h3_grid(h3_res: int = 3) -> list:
    """Формирует полный набор сухопутных гексагонов Uber H3 по всем материкам планеты."""
    lats = np.arange(-54.0, 73.0, 1.75)
    lons = np.arange(-165.0, 176.0, 1.75)
    h3_set = set()
    for lat in lats:
        for lon in lons:
            if _is_continent_point(float(lat), float(lon)):
                h3_set.add(latlon_to_h3(float(lat), float(lon), res=h3_res))
    return sorted(list(h3_set))
# ==============================================================================
# 2. УНИВЕРСАЛЬНОЕ NOSQL-ХРАНИЛИЩЕ (MONGODB ATLAS + JSON DOCUMENT STORE)
# ==============================================================================
class HeterogeneousNoSQLStore:
    COLLECTIONS = {
        "meteo_timeseries": "Вложенные 14-дневные временные ряды метеопараметров (Open-Meteo JSON)",
        "active_wildfires_geojson": "Геопространственные объекты GeoJSON реальных пожаров (NASA FIRMS VIIRS / EONET)",
        "climate_teleconnections": "Полуструктурированные планетарные индексы засухи (NOAA SOI)",
        "hybrid_risk_predictions": "Выходные прогнозы гибридной модели с интервалами и весами α(t)",
        "etl_pipeline_logs": "Журналы синхронизации и контроля качества разнородных источников",
    }

    def __init__(self, mongo_uri: str = None, db_name: str = "wildfire_hybrid_nosql", local_dir: str = "nosql_data"):
        self.mongo_uri = mongo_uri or _get_secret("MONGO_URI", "")
        self.db_name = db_name
        self.local_dir = local_dir
        self.db = None
        self.backend_name = "Local Document Store (JSON-NoSQL)"

        if self.mongo_uri and PYMONGO_AVAILABLE:
            try:
                client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=4000)
                client.admin.command("ping")
                self.db = client[self.db_name]
                self.db["active_wildfires_geojson"].create_index([("geometry", GEOSPHERE)])
                self.db["hybrid_risk_predictions"].create_index([("geometry", GEOSPHERE)])
                self.backend_name = f"MongoDB Atlas ({self.db_name})"
            except Exception:
                self.db = None

        if self.db is None:
            os.makedirs(self.local_dir, exist_ok=True)

    def _file_path(self, collection: str) -> str:
        return os.path.join(self.local_dir, f"{collection}.json")

    def save_documents(self, collection: str, documents: list, overwrite: bool = False):
        if not documents:
            return
        if self.db is not None:
            col = self.db[collection]
            if overwrite:
                col.delete_many({})
            col.insert_many(documents)
        else:
            path = self._file_path(collection)
            current = []
            if not overwrite and os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        current = json.load(f)
                except Exception:
                    current = []
            current.extend(documents)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(current[-6000:], f, ensure_ascii=False, default=str)

    def get_summary_table(self) -> list:
        summary = []
        for col_name, desc in self.COLLECTIONS.items():
            doc = self.get_latest_document(col_name)
            count = self.count_documents(col_name)
            summary.append({
                "Коллекция NoSQL": col_name,
                "Тип и структура данных": desc,
                "Документов в БД": count,
                "Ключи схемы": ", ".join(list(doc.keys())[:6]) if doc else "пусто",
            })
        return summary

    def count_documents(self, collection: str) -> int:
        if self.db is not None:
            return self.db[collection].count_documents({})
        path = self._file_path(collection)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return len(json.load(f))
        return 0

    def get_latest_document(self, collection: str) -> dict:
        if self.db is not None:
            doc = self.db[collection].find_one({}, {"_id": 0})
            return doc or {}
        path = self._file_path(collection)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                arr = json.load(f)
            return arr[-1] if arr else {}
        return {}
# ==============================================================================
# 3. ETL-КОНВЕЙЕР СБОРА РЕАЛЬНЫХ РАЗНОРОДНЫХ ДАННЫХ С ПЛАНЕТЫ
# ==============================================================================
class RealGlobalWildfireETL:
    GLOBAL_ANCHOR_COORDS = [
        (53.90, 27.56), (52.10, 27.50), (48.85, 2.35), (40.41, -3.70), (38.00, 23.72), (59.33, 18.06),
        (55.75, 37.61), (61.50, 95.00), (52.00, 113.50), (64.00, 135.00), (43.11, 131.88),
        (28.61, 77.20), (13.75, 100.50), (35.68, 139.69), (-2.50, 112.90),
        (37.77, -122.41), (45.52, -122.67), (34.05, -118.24), (53.54, -113.49), (64.20, -149.49),
        (45.50, -73.56), (25.76, -80.19), (19.43, -99.13),
        (-3.46, -62.21), (-12.50, -55.00), (-15.79, -47.88), (-33.44, -70.66), (-34.60, -58.38),
        (30.04, 31.23), (9.08, 7.39), (-1.29, 36.82), (-15.41, 28.28), (-26.20, 28.04),
        (-19.00, 134.00), (-33.86, 151.20), (-31.95, 115.86),
    ]

    def __init__(self, store: HeterogeneousNoSQLStore):
        self.store = store

    def fetch_real_active_wildfires(self, h3_res: int = 3) -> pd.DataFrame:
        now_iso = datetime.now(timezone.utc).isoformat()
        docs = []

        firms_key = _get_secret("NASA_KEY", "") or _get_secret("NASA_FIRMS_KEY", "")
        if firms_key:
            try:
                base_firms = "https://" + "firms.modaps.eosdis.nasa.gov/api/area/csv"
                url = f"{base_firms}/{firms_key}/VIIRS_SNPP_NRT/world/1"
                r = requests.get(url, timeout=12)
                if r.status_code == 200 and "latitude" in r.text:
                    df_f = pd.read_csv(io.StringIO(r.text))
                    if "frp" in df_f.columns:
                        df_f = df_f.sort_values("frp", ascending=False)
                    df_f = df_f.head(800)
                    for _, row in df_f.iterrows():
                        lat, lon = float(row["latitude"]), float(row["longitude"])
                        docs.append({
                            "source": "NASA_FIRMS_VIIRS_SNPP_NRT",
                            "ingested_at": now_iso,
                            "h3_index": latlon_to_h3(lat, lon, res=h3_res),
                            "geometry": {"type": "Point", "coordinates": [lon, lat]},
                            "attributes": {
                                "acq_date": str(row.get("acq_date", "")),
                                "brightness_k": float(row.get("bright_ti4", 330.0)),
                                "frp_mw": float(row.get("frp", 15.0)),
                                "confidence": str(row.get("confidence", "nominal")),
                            }
                        })
            except Exception:
                pass

        if not docs:
            try:
                eonet_url = "https://" + "eonet.gsfc.nasa.gov/api/v3/events?category=wildfires&status=open&limit=250"
                resp = requests.get(eonet_url, timeout=10)
                if resp.status_code == 200:
                    events = resp.json().get("events", [])
                    for ev in events:
                        geoms = ev.get("geometry", [])
                        if not geoms:
                            continue
                        latest_g = geoms[-1]
                        coords = latest_g.get("coordinates", [])
                        if len(coords) >= 2 and isinstance(coords[0], (int, float)):
                            lon, lat = float(coords[0]), float(coords[1])
                            mag_val = latest_g.get("magnitudeValue")
                            docs.append({
                                "source": "NASA_EONET_v3_REALTIME",
                                "event_id": ev.get("id"),
                                "title": ev.get("title", "Active Wildfire"),
                                "ingested_at": now_iso,
                                "h3_index": latlon_to_h3(lat, lon, res=h3_res),
                                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                                "attributes": {
                                    "event_date": latest_g.get("date", now_iso),
                                    "frp_mw": float(mag_val) if mag_val is not None else 25.0,
                                    "confidence": "verified_satellite",
                                }
                            })
            except Exception:
                pass

        self.store.save_documents("active_wildfires_geojson", docs, overwrite=True)
        if not docs:
            return pd.DataFrame(columns=["lat", "lon", "h3_index", "title", "frp_mw"])

        return pd.DataFrame([
            {
                "lat": d["geometry"]["coordinates"][1],
                "lon": d["geometry"]["coordinates"][0],
                "h3_index": d["h3_index"],
                "title": d.get("title", d["source"]),
                "frp_mw": d["attributes"].get("frp_mw", 20.0),
            }
            for d in docs
        ])

    def fetch_noaa_soi_teleconnection(self) -> dict:
        now_iso = datetime.now(timezone.utc).isoformat()
        soi_val = 0.0
        status = "fallback"
        try:
            url = "https://" + "www.cpc.ncep.noaa.gov/data/indices/soi"
            r = requests.get(url, timeout=6)
            if r.status_code == 200:
                lines = [ln.strip() for ln in r.text.splitlines() if ln.strip() and ln.strip()[0].isdigit()]
                if lines:
                    parts = lines[-1].split()
                    nums = [float(x) for x in parts[1:] if x != "-999.9"]
                    if nums:
                        soi_val = nums[-1]
                        status = "NOAA_CPC_ONLINE"
        except Exception:
            pass

        doc = {
            "index_name": "NOAA_SOI_Southern_Oscillation",
            "ingested_at": now_iso,
            "latest_value": soi_val,
            "regime_interpretation": "El Nino (повышенная засушливость тропиков)" if soi_val < -0.5 else "Neutral / La Nina",
            "source_status": status,
        }
        self.store.save_documents("climate_teleconnections", [doc], overwrite=True)
        return doc

    def fetch_global_open_meteo_batch(self, seq_len: int = 14) -> tuple:
        now_iso = datetime.now(timezone.utc).isoformat()
        lats_str = ",".join([f"{c[0]:.2f}" for c in self.GLOBAL_ANCHOR_COORDS])
        lons_str = ",".join([f"{c[1]:.2f}" for c in self.GLOBAL_ANCHOR_COORDS])

        anchor_records = []
        meteo_docs = []
        online = False

        try:
            base_om = "https://" + "https://open-meteo.com"
            url = (
                f"{base_om}?latitude={lats_str}&longitude={lons_str}"
                f"&daily=temperature_2m_max,relative_humidity_2m_min,precipitation_sum,"
                f"wind_speed_10m_max,wind_direction_10m_dominant&past_days={seq_len}&forecast_days=1&timezone=UTC"
            )
            resp = requests.get(url, timeout=12)
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, list):
                    for idx, item in enumerate(payload):
                        daily = item["daily"]
                        lat, lon = self.GLOBAL_ANCHOR_COORDS[idx]
                        t_arr = np.array(daily["temperature_2m_max"][-seq_len:], dtype=np.float32)
                        rh_arr = np.array(daily["relative_humidity_2m_min"][-seq_len:], dtype=np.float32)
                        p_arr = np.array(daily["precipitation_sum"][-seq_len:], dtype=np.float32)
                        w_arr = np.array(daily["wind_speed_10m_max"][-seq_len:], dtype=np.float32) / 3.6
                        d_arr = np.array(daily["wind_direction_10m_dominant"][-seq_len:], dtype=np.float32)

                        t_arr = pd.Series(t_arr).ffill().bfill().values
                        rh_arr = pd.Series(rh_arr).ffill().bfill().values
                        p_arr = pd.Series(p_arr).fillna(0.0).values
                        w_arr = pd.Series(w_arr).ffill().bfill().values
                        d_arr = pd.Series(d_arr).ffill().bfill().values

                        h_code = latlon_to_h3(lat, lon, res=3)
                        anchor_records.append({
                            "lat": lat, "lon": lon, "h3_index": h_code,
                            "temp": t_arr, "rh": rh_arr, "precip": p_arr, "wind": w_arr, "dir": d_arr
                        })
                        meteo_docs.append({
                            "anchor_id": idx,
                            "h3_index": h_code,
                            "coordinates": [lon, lat],
                            "ingested_at": now_iso,
                            "source": "Open-Meteo Multi-Point Batch API",
                            "timeseries_14d": {
                                "temp_max_c": np.round(t_arr, 2).tolist(),
                                "humidity_min_pct": np.round(rh_arr, 1).tolist(),
                                "precip_sum_mm": np.round(p_arr, 2).tolist(),
                                "wind_max_ms": np.round(w_arr, 2).tolist(),
                                "wind_dir_deg": np.round(d_arr, 1).tolist(),
                            }
                        })
                    online = True
        except Exception:
            online = False

        if meteo_docs:
            self.store.save_documents("meteo_timeseries", meteo_docs, overwrite=True)

        return anchor_records, online
