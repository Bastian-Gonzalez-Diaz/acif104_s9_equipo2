"""Frontend: interfaz web de alerta temprana de cambio de carrera (versión de la fase 4)."""
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Alerta temprana de cambio de carrera", page_icon="🎓", layout="wide")


@st.cache_data
def obtener(ruta):
    r = requests.get(f"{API}{ruta}", timeout=30)
    r.raise_for_status()
    return r.json()


try:
    salud = obtener("/salud")
except Exception:
    st.error(f"No se pudo conectar con el backend en {API}. Inicie primero la API con: uvicorn api:app")
    st.stop()

st.title("🎓 Alerta temprana de cambio de carrera")
st.caption(f"Región del Biobío · Modelo: {salud['modelo']} · Umbral de alerta: {salud['umbral']:.1%} de probabilidad")

pestana_eval, pestana_mon = st.tabs(["Evaluar estudiante", "Monitoreo"])

# ---------------- Pestaña 1: evaluación ----------------
with pestana_eval:
    programas = pd.DataFrame(obtener("/programas"))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Programa de estudios")
        inst = st.selectbox("Institución", sorted(programas["nomb_inst"].unique()))
        p = programas[programas["nomb_inst"] == inst]
        sede = st.selectbox("Sede", sorted(p["nomb_sede"].unique()))
        p = p[p["nomb_sede"] == sede]
        carrera = st.selectbox("Carrera", sorted(p["nomb_carrera"].unique()))
        p = p[p["nomb_carrera"] == carrera].copy()
        p["opcion"] = p["jornada"] + " · " + p["modalidad"] + " · código " + p["codigo_unico"]
        opcion = st.selectbox("Jornada y modalidad", p["opcion"])
        codigo = p.loc[p["opcion"] == opcion, "codigo_unico"].iloc[0]

    with col2:
        st.subheader("2. Datos del estudiante")
        genero = st.radio("Género", ["Femenino", "Masculino"], horizontal=True)
        edad = st.number_input("Edad (años cumplidos)", min_value=salud["edad_min"],
                               max_value=salud["edad_max"], value=20, step=1)

    if st.button("Evaluar riesgo", type="primary"):
        r = requests.post(f"{API}/predecir", timeout=30, json={
            "codigo_unico": codigo, "gen_alu": genero, "edad": int(edad)})

        if r.status_code != 200:
            st.error(r.json().get("detail", "Error en la predicción."))
        else:
            res = r.json()
            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilidad de cambio de carrera", f"{res['probabilidad']:.1%}")
            m2.metric("Umbral de alerta", f"{res['umbral']:.1%}")
            m3.metric("Código de la predicción", res["id_prediccion"])

            if res["alerta"]:
                st.error(f"🔴 {res['mensaje']}")
            else:
                st.success(f"🟢 {res['mensaje']}")

            st.subheader("¿Por qué el modelo entrega este resultado?")
            factores = pd.DataFrame(res["factores"])
            st.bar_chart(factores.set_index("variable")["contribucion"])
            st.dataframe(factores.rename(columns={
                "variable": "Variable", "contribucion": "Contribución SHAP", "efecto": "Efecto"}),
                hide_index=True, use_container_width=True)
            st.caption("Valores positivos aumentan el riesgo y valores negativos lo disminuyen. La probabilidad está "
                       "calibrada con datos de validación; el promedio de la región es cercano a 4 %. "
                       "Guarde el código de la predicción para registrar después el resultado real.")

# ---------------- Pestaña 2: monitoreo ----------------
with pestana_mon:
    if st.button("Actualizar monitoreo"):
        st.rerun()
    mon = requests.get(f"{API}/monitoreo", timeout=30).json()

    if mon["total"] == 0:
        st.info("Aún no se han realizado predicciones.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Predicciones", mon["total"])
        b.metric("Alertas emitidas", mon["alertas"])
        c.metric("Tasa de alertas", f"{mon['tasa_alertas']:.1%}",
                 f"esperada {mon['tasa_alertas_esperada']:.1%}", delta_color="off")
        d.metric("Tiempo de respuesta", f"{mon['latencia_promedio_ms']} ms")

        if mon["posible_desviacion"]:
            st.warning("⚠️ La tasa de alertas difiere en más de 10 puntos de la esperada. Revise el modelo.")

        st.subheader("Deriva de los datos")
        if mon["deriva"] is None:
            st.info("Se necesitan al menos 30 predicciones para calcular la deriva (PSI y Kolmogorov-Smirnov).")
        else:
            dv = mon["deriva"]
            e1, e2, e3 = st.columns(3)
            e1.metric("PSI de la edad", dv["psi_edad"], dv["nivel_edad"], delta_color="off")
            e2.metric("PSI de la probabilidad", dv["psi_probabilidad"], dv["nivel_probabilidad"], delta_color="off")
            e3.metric("Kolmogorov-Smirnov (edad)", dv["ks_edad"], f"valor p = {dv['ks_valor_p']}", delta_color="off")
            if "importante" in (dv["nivel_edad"], dv["nivel_probabilidad"]):
                st.warning("⚠️ Cambio importante en la distribución de los datos: se recomienda reentrenar el modelo.")
            st.caption("PSI menor a 0,10: estable · entre 0,10 y 0,25: cambio moderado · mayor a 0,25: cambio importante.")

        st.subheader("Desempeño real")
        if "resultados_registrados" in mon:
            f1_, f2_, f3_ = st.columns(3)
            f1_.metric("Resultados registrados", mon["resultados_registrados"])
            f2_.metric("Precisión real", f"{mon['precision_real']:.1%}")
            f3_.metric("Recall real", f"{mon['recall_real']:.1%}")
        else:
            st.info("Aún no se registran resultados reales.")

        ultimas = pd.DataFrame(mon["ultimas"])
        with st.form("registro_real"):
            st.markdown("**Registrar el resultado real de una predicción**")
            idp = st.selectbox("Código de la predicción", ultimas["id_prediccion"].tolist()[::-1])
            real = st.radio("¿El estudiante cambió de carrera?", ["No", "Sí"], horizontal=True)
            if st.form_submit_button("Guardar resultado"):
                rr = requests.post(f"{API}/resultado_real", timeout=30,
                                   json={"id_prediccion": idp, "cambio_real": int(real == "Sí")})
                st.success("Resultado guardado.") if rr.status_code == 200 else st.error(rr.json().get("detail"))

        ultimas["probabilidad"] = ultimas["probabilidad"].astype(float)
        st.subheader("Probabilidades de las últimas predicciones")
        st.line_chart(ultimas["probabilidad"])
        st.dataframe(ultimas, hide_index=True, use_container_width=True)
