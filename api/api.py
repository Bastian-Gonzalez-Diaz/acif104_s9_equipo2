"""Backend: API REST para la alerta temprana de cambio de carrera (versión de la fase 4)."""
import csv
import os
import time
import uuid
from datetime import datetime
from typing import List

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scipy import sparse
from scipy.stats import ks_2samp
from xgboost import XGBClassifier

RUTA_MODELO = os.getenv("RUTA_MODELO", "modelo_cambio_carrera.joblib")
RUTA_XGB = os.getenv("RUTA_XGB", "modelo_xgboost.json")
RUTA_LOG = os.getenv("RUTA_LOG", "registro_predicciones.csv")
RUTA_REAL = os.getenv("RUTA_REAL", "registro_resultados.csv")

# ---------- Carga del modelo (una sola vez, al iniciar) ----------
art = joblib.load(RUTA_MODELO)
prep = art["preprocesador"]
calibrador = art["calibrador"]
UMBRAL = art["umbral"]
COLUMNAS = art["columnas"]
GRUPOS = np.array(art["grupos"])
TASA_ESPERADA = art["tasa_alertas_esperada"]
EDAD_MIN, EDAD_MAX = art["edad_min"], art["edad_max"]

clf = XGBClassifier()
clf.load_model(RUTA_XGB)
booster = clf.get_booster()

CATALOGO = art["catalogo"].copy()
CATALOGO["codigo_unico"] = CATALOGO["codigo_unico"].astype(str)
CATALOGO = CATALOGO.set_index("codigo_unico")

app = FastAPI(
    title="API de alerta temprana de cambio de carrera",
    description=("Predice la probabilidad de cambio de carrera (Biobío, MINEDUC 2025), explica cada "
                 "predicción con SHAP y monitorea desempeño real y deriva de los datos."),
    version="2.0",
)


class Estudiante(BaseModel):
    codigo_unico: str
    gen_alu: str
    edad: int


class ResultadoReal(BaseModel):
    id_prediccion: str
    cambio_real: int


# ---------- Funciones internas ----------
def armar_fila(e: Estudiante) -> pd.DataFrame:
    """Construye el registro completo que espera el modelo."""
    if e.codigo_unico not in CATALOGO.index:
        raise HTTPException(404, f"Programa '{e.codigo_unico}' no encontrado en el catálogo.")
    if e.gen_alu not in ("Masculino", "Femenino"):
        raise HTTPException(422, "gen_alu debe ser 'Masculino' o 'Femenino'.")
    if not (EDAD_MIN <= e.edad <= EDAD_MAX):
        raise HTTPException(422, f"La edad debe estar entre {EDAD_MIN} y {EDAD_MAX} años.")
    fila = CATALOGO.loc[[e.codigo_unico]].reset_index()
    fila["gen_alu"] = e.gen_alu
    fila["edad"] = float(e.edad)
    return fila[COLUMNAS]


def transformar(fila: pd.DataFrame):
    Xs = prep.transform(fila)
    return Xs if sparse.issparse(Xs) else sparse.csr_matrix(Xs)


def explicar(Xs, top: int = 5) -> list:
    """Valores SHAP exactos (TreeSHAP), agregados por variable original (escala log-odds del modelo)."""
    contrib = booster.predict(xgb.DMatrix(Xs), pred_contribs=True)[0, :-1]
    por_variable = pd.Series(contrib).groupby(GRUPOS).sum()
    principales = por_variable.abs().sort_values(ascending=False).index[:top]
    return [
        {"variable": v, "contribucion": round(float(por_variable[v]), 4),
         "efecto": "aumenta el riesgo" if por_variable[v] > 0 else "disminuye el riesgo"}
        for v in principales
    ]


def registrar(id_pred, e: Estudiante, crudo: float, prob: float, alerta: bool, ms: float) -> None:
    """Guarda cada predicción en un CSV para el monitoreo."""
    nuevo = not os.path.exists(RUTA_LOG)
    with open(RUTA_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["id_prediccion", "fecha_hora", "codigo_unico", "gen_alu", "edad",
                        "puntaje_crudo", "probabilidad", "alerta", "latencia_ms"])
        w.writerow([id_pred, datetime.now().isoformat(timespec="seconds"), e.codigo_unico, e.gen_alu,
                    e.edad, round(crudo, 4), round(prob, 4), int(alerta), round(ms, 1)])


def psi(valores, bordes, prop_ref) -> float:
    """Índice de estabilidad de la población (PSI) respecto de la distribución de entrenamiento."""
    bins = np.round(np.array(bordes), 4)   # probabilidades registradas con 4 decimales: se redondean también los bordes para no separar empates
    actual = np.histogram(np.round(valores, 4), bins=bins)[0] / max(len(valores), 1)
    a = np.clip(actual, 1e-4, None)
    r = np.clip(np.array(prop_ref), 1e-4, None)
    return float(np.sum((a - r) * np.log(a / r)))


def nivel_psi(valor: float) -> str:
    return "estable" if valor < 0.10 else ("cambio moderado" if valor < 0.25 else "cambio importante")


# ---------- Endpoints ----------
@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo": art["nombre"], "umbral": UMBRAL, "programas": len(CATALOGO),
            "edad_min": EDAD_MIN, "edad_max": EDAD_MAX}


@app.get("/programas")
def programas():
    cols = ["nomb_inst", "nomb_sede", "nomb_carrera", "jornada", "modalidad"]
    return CATALOGO[cols].fillna("").reset_index().to_dict(orient="records")


@app.post("/predecir")
def predecir(e: Estudiante):
    inicio = time.perf_counter()
    fila = armar_fila(e)
    Xs = transformar(fila)
    crudo = float(clf.predict_proba(Xs)[0, 1])
    prob = float(calibrador.predict([crudo])[0])
    alerta = prob >= UMBRAL
    factores = explicar(Xs)
    ms = (time.perf_counter() - inicio) * 1000
    id_pred = uuid.uuid4().hex[:8]
    registrar(id_pred, e, crudo, prob, alerta, ms)
    return {
        "id_prediccion": id_pred,
        "probabilidad": round(prob, 4),
        "umbral": round(UMBRAL, 4),
        "alerta": bool(alerta),
        "mensaje": ("Riesgo alto: se recomienda seguimiento preventivo." if alerta
                    else "Riesgo bajo: no se requiere acción inmediata."),
        "factores": factores,
        "latencia_ms": round(ms, 1),
    }


@app.post("/predecir_lote")
def predecir_lote(estudiantes: List[Estudiante]):
    return [predecir(e) for e in estudiantes]


@app.post("/resultado_real")
def resultado_real(r: ResultadoReal):
    """Registra si el estudiante cambió de carrera realmente, para medir el desempeño en producción."""
    if r.cambio_real not in (0, 1):
        raise HTTPException(422, "cambio_real debe ser 0 o 1.")
    if not os.path.exists(RUTA_LOG) or r.id_prediccion not in set(pd.read_csv(RUTA_LOG)["id_prediccion"].astype(str)):
        raise HTTPException(404, f"No existe la predicción '{r.id_prediccion}'.")
    nuevo = not os.path.exists(RUTA_REAL)
    with open(RUTA_REAL, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["id_prediccion", "fecha_hora", "cambio_real"])
        w.writerow([r.id_prediccion, datetime.now().isoformat(timespec="seconds"), r.cambio_real])
    return {"estado": "registrado", "id_prediccion": r.id_prediccion}


@app.get("/monitoreo")
def monitoreo():
    if not os.path.exists(RUTA_LOG):
        return {"total": 0, "tasa_alertas_esperada": round(TASA_ESPERADA, 4)}
    log = pd.read_csv(RUTA_LOG)
    log["id_prediccion"] = log["id_prediccion"].astype(str)
    tasa = float(log["alerta"].mean())
    out = {
        "total": int(len(log)),
        "alertas": int(log["alerta"].sum()),
        "tasa_alertas": round(tasa, 4),
        "tasa_alertas_esperada": round(TASA_ESPERADA, 4),
        "probabilidad_promedio": round(float(log["probabilidad"].mean()), 4),
        "latencia_promedio_ms": round(float(log["latencia_ms"].mean()), 1),
        "posible_desviacion": bool(len(log) >= 30 and abs(tasa - TASA_ESPERADA) > 0.10),
    }
    # Desempeño real (solo con predicciones cuyo resultado ya se registró)
    if os.path.exists(RUTA_REAL):
        real = pd.read_csv(RUTA_REAL).drop_duplicates("id_prediccion", keep="last")
        real["id_prediccion"] = real["id_prediccion"].astype(str)
        m = log.merge(real[["id_prediccion", "cambio_real"]], on="id_prediccion")
        if len(m):
            tp = int(((m["alerta"] == 1) & (m["cambio_real"] == 1)).sum())
            out["resultados_registrados"] = int(len(m))
            out["cambios_reales"] = int(m["cambio_real"].sum())
            out["precision_real"] = round(tp / max(int(m["alerta"].sum()), 1), 4)
            out["recall_real"] = round(tp / max(int(m["cambio_real"].sum()), 1), 4)
    # Deriva de los datos de entrada y de la probabilidad (mínimo 30 predicciones)
    if len(log) >= 30:
        p_edad = psi(log["edad"], art["ref_edad_bordes"], art["ref_edad_prop"])
        p_prob = psi(log["probabilidad"], art["ref_p_bordes"], art["ref_p_prop"])
        ks = ks_2samp(log["edad"], np.array(art["ref_edad_valores"]))
        out["deriva"] = {
            "psi_edad": round(p_edad, 4), "nivel_edad": nivel_psi(p_edad),
            "psi_probabilidad": round(p_prob, 4), "nivel_probabilidad": nivel_psi(p_prob),
            "ks_edad": round(float(ks.statistic), 4), "ks_valor_p": round(float(ks.pvalue), 4),
        }
    else:
        out["deriva"] = None
    out["ultimas"] = log.tail(20).astype(str).to_dict(orient="records")
    return out
