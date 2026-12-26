# Alerta temprana de cambio de carrera — Región del Biobío

**ACIF104 Aprendizaje de Máquina · Universidad Andrés Bello · Sumativa 12 (informe final) · Grupo 2**

Integrantes: Christian Fuentes, Bastián González, Javier Jorquera y Andrea Luna

---

## 1. Descripción del proyecto

Las instituciones de educación superior necesitan identificar a tiempo a los estudiantes con mayor probabilidad de cambiar de carrera, para orientar acciones de acompañamiento y retención. Este proyecto construye un modelo de aprendizaje automático que estima el riesgo de cambio de carrera de un estudiante y lo pone a disposición de usuarios no técnicos mediante una aplicación web con explicación de cada predicción.

- **Datos:** matrícula de educación superior 2025 de la Región del Biobío, publicada por el Ministerio de Educación de Chile (datos abiertos MINEDUC). 136.290 registros y 53 variables.
- **Variable objetivo:** 'cambio_carrera' (1 = cambio interno o externo de carrera, 0 = sin cambio). La clase positiva representa aproximadamente el 4 % de los registros.
- **Fuga de información:** se excluyeron `forma_ingreso` (usada para construir el objetivo) y las variables de año y semestre de ingreso a la carrera de origen y actual, que permiten reconstruir directamente el cambio de carrera.

## 2. Resultados principales

| Etapa | Resultado |
|---|---|
| Machine Learning | 3 modelos (Regresión Logística, Random Forest, XGBoost) × 4 estrategias de balanceo (sin balanceo, ROS, SMOTE, RUS) = 12 combinaciones, repetidas con 5 particiones aleatorias (media ± desviación estándar). Mejor: **XGBoost + SMOTE**. |
| Deep Learning | 3 arquitecturas: MLP (F1 = 0,3359), red con embeddings (F1 = 0,3102) y ResNet tabular (F1 = 0,3209), con umbral ajustado. Se entrenaron con las variables de la versión 1 y **no se reentrenaron con la versión 2** (limitación declarada en el informe). |
| Versión 2 de los datos | Edad numérica en lugar de la fecha de nacimiento, sin variables constantes ni redundantes y con `cod_inst` y `cod_sede` como categorías: 44 → 39 variables y 1.825 → 1.274 columnas. - |
| Refinamiento | Búsqueda aleatoria (24 combinaciones, validación cruzada de 3 particiones) con el **umbral dentro del criterio** (F1 con el mejor umbral de cada pliegue): F1 de validación cruzada 0,3096 ± 0,0030 (por defecto) frente a 0,3209 ± 0,0120 (elegida). Calibración isotónica de las probabilidades. |
| Evaluación en datos no vistos (prueba) | Precisión = 0,3452 · Recall = 0,2720 · F1 = 0,3042 · ROC AUC = 0,8484 (versión 1: F1 = 0,2816, AUC = 0,8283). La mejora del F1 es modesta; la del AUC y la calibración es más clara (error de calibración 0,053 → 0,005). |
| Desempeño por grupos | Funciona mejor en institutos profesionales, programas a distancia/semipresenciales y estudiantes mayores, y mal en universidades, CFT y estudiantes jóvenes (ver el informe, sección 4.2). |
| Interpretabilidad | SHAP (TreeSHAP exacto) global, agregado por variable original y para 3 casos particulares. La variable más influyente es la edad. |
| Aplicación | Backend FastAPI + frontend Streamlit con probabilidad calibrada, explicación SHAP, predicción por lotes, registro del resultado real y monitoreo con deriva (PSI y Kolmogorov-Smirnov). |

## 3. Estructura del repositorio

```
acif104_s12_equipo2
├── README.md
├── .gitignore
├── notebook/
│   └── acif104_s12_equipo2.ipynb       # Análisis completo: EDA, modelos, SHAP, fase final (sección 17) y pruebas de la API
├── data/
│   └── matricula_biobio_dataset.zip  # Dataset comprimido (CSV con separador ";")
├── api/
│   ├── api.py                        # Backend (FastAPI)
│   ├── app.py                        # Frontend (Streamlit)
│   ├── modelo_cambio_carrera.joblib  # Preprocesador, umbral, catálogo de programas, etc.
│   ├── modelo_xgboost.json           # Clasificador XGBoost en formato nativo
│   └── requirements.txt              # Dependencias con versiones fijas
└── docs/
    ├── acif104_s12_equipo2.pdf     
    └── capturas/                     # Capturas de la aplicación en funcionamiento
```

## 4. Requisitos

- **Python 3.12** (recomendado). Las versiones de las librerías fijadas en `requirements.txt` no tienen instaladores para Python 3.14.
- Windows, macOS o Linux.
- Para el notebook: una cuenta de Google (Google Colab).

## 5. Notebook en Google Colab

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anluni/acif104_s12_equipo2/blob/main/notebook/acif104_s12_equipo2.ipynb)

### 5.1 Ver el notebook sin ejecutarlo

El notebook se guardó **con todos sus resultados** (tablas, gráficos y métricas), por lo que se puede revisar sin ejecutar nada:

- **En GitHub:** abrir `notebook/acif104_s12_equipo2.ipynb`. GitHub muestra el código y los resultados.
- **En Colab:** presionar el botón **Abrir en Colab** de arriba.
- Si GitHub no logra mostrar el archivo por su tamaño, usar [nbviewer](https://nbviewer.org/github/anluni/acif104_s12_equipo2/blob/main/notebook/acif104_s12_equipo2.ipynb).

### 5.2 Estructura del notebook

| Sección del notebook | Contenido | Sección del informe |
|---|---|---|
| 1 | Obtención de los datos | 1.4 |
| 2 (2.1 a 2.7) | Análisis exploratorio: descripción de variables, estadísticas, completitud, correctitud, outliers, distribuciones, correlaciones y relación con el cambio de carrera | Anexo A |
| 3 | Preparación de los datos, variable objetivo y exclusión de variables con fuga de información | 3.4 |
| 4 y 5 | Partición estratificada (70/15/15) y preprocesamiento | 3.4 |
| 6 a 10 | Balanceo (ROS, SMOTE, RUS) y modelos de Machine Learning (Regresión Logística, Random Forest, XGBoost) | 3.4 y 3.5.1 |
| 11 | Selección del mejor modelo, curva ROC y matriz de confusión | 3.5.1 |
| 13.1 a 13.6 | Arquitecturas de Deep Learning (MLP, red con embeddings, ResNet tabular) y comparación con ML | 3.5.2 y 3.5.3 |
| 13.7 | Refinamiento: hiperparámetros, ajuste del umbral y evaluación en prueba | 3.6 y 4.1 |
| 14 | Interpretabilidad con SHAP (global y casos particulares) | 4.2 y 4.3 |
| 15 | Exportación del modelo, backend (FastAPI), frontend (Streamlit) y pruebas de la API | 3.7 |
| 16 | Conclusiones de la fase 3 | 7 |
| 17 (17.1 a 17.10) | **Fase final (versión 2):** datos con edad numérica, comparación v1 vs v2, búsqueda con el umbral dentro del criterio, variabilidad con 5 particiones, calibración, evaluación en prueba, desempeño por grupos, SHAP, exportación de la aplicación v2 y pruebas de la API | 3.4 a 3.7 y 4 |

### 5.3 Ejecutar el notebook

1. Presionar **Abrir en Colab** (o en Colab: **Archivo → Subir notebook**).
2. Descargar `data/matricula_biobio_dataset.zip` y descomprimirlo (clic derecho → **Extraer todo**). El dataset se entrega comprimido porque supera el límite de 25 MB de GitHub.
3. En el panel de archivos de Colab (ícono de carpeta, a la izquierda), subir `matricula_biobio_dataset.csv` y **esperar a que la carga termine** antes de continuar. El archivo completo tiene 136.291 líneas, incluido el encabezado, y se puede verificar con `!wc -l matricula_biobio_dataset.csv`.
4. Ejecutar todo: **Entorno de ejecución → Ejecutar todas**. La ejecución completa tarda más de una hora (la sección 17 sola tarda entre 40 y 60 minutos).
5. Al finalizar, la sección 15 (fase 3) genera la carpeta `app_cambio_carrera/` y la sección 17.9 (fase final) genera la carpeta `api/` con los archivos de la aplicación versión 2. Las celdas de la sección 17 están escritas para ejecutarse de forma independiente (releen el CSV), y la celda de variabilidad (17.4) es la más lenta (decenas de minutos, por Random Forest).
6. **Dataset:** al descomprimir el ZIP, el CSV queda dentro de una subcarpeta; subir al entorno el archivo `matricula_biobio_dataset.csv` (no la carpeta).

## 6. Instalación y ejecución de la aplicación

### 6.1 Instalación (solo la primera vez)

Abrir una terminal dentro de la carpeta `api/`:

**Windows (PowerShell):**
```powershell
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell bloquea la activación del ambiente, ejecutar antes:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**macOS / Linux:**
```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 6.2 Ejecución

Se necesitan **dos terminales**, ambas dentro de `api/` y con el ambiente activado.

**Terminal 1: backend**
```bash
uvicorn api:app --reload
```
- API: http://localhost:8000
- Documentación interactiva: http://localhost:8000/docs

**Terminal 2: frontend**
```bash
streamlit run app.py
```
- Aplicación web: http://localhost:8501

Para detener la aplicación, presionar `Ctrl + C` en cada terminal.

### 6.3 Uso

1. En la pestaña **Evaluar estudiante**, seleccionar institución, sede, carrera, jornada y modalidad, junto con el género y la **edad** (años cumplidos) del estudiante.
2. Presionar **Evaluar riesgo**. La aplicación muestra la **probabilidad estimada de cambio de carrera**, el umbral de alerta (18,2 %), un mensaje y las cinco variables que más influyen en la predicción según SHAP.
3. En la pestaña **Monitoreo**, revisar el número de predicciones, la tasa de alertas comparada con la esperada, el tiempo de respuesta, la **deriva de los datos** (PSI de la edad y de la probabilidad, y prueba de Kolmogorov-Smirnov de la edad; se calculan con al menos 30 predicciones) y el **desempeño real** (precisión y recall), que se calcula cuando se registra el resultado real de las predicciones con el formulario de la misma pestaña.

> La probabilidad está **calibrada** (regresión isotónica ajustada en validación): un valor de 10 % significa que, entre estudiantes con características similares, se espera que cerca de 10 de cada 100 cambien de carrera. El modelo **no debe usarse** para decidir sobre estudiantes jóvenes de universidades o de centros de formación técnica, grupos donde casi no detecta casos (ver el informe, sección 4.2).

## 7. API (backend)

| Endpoint | Método | Descripción |
|---|---|---|
| `/salud` | GET | Estado del servicio, modelo, umbral y rango de edad válido. |
| `/programas` | GET | Catálogo de los 1.640 programas de estudio. |
| `/predecir` | POST | Probabilidad calibrada, alerta y explicación SHAP de un estudiante. |
| `/predecir_lote` | POST | Predicción para una lista de estudiantes. |
| `/resultado_real` | POST | Registra si el estudiante cambió de carrera (0 o 1) para calcular la precisión y el recall reales. |
| `/monitoreo` | GET | Indicadores de uso, deriva (PSI y Kolmogorov-Smirnov) y desempeño real. |

Ejemplo de solicitud a `/predecir` (la edad se entrega como número entero entre 15 y 80):
```json
{
  "codigo_unico": "I456S4C42J2V1",
  "gen_alu": "Femenino",
  "edad": 40
}
```

Ejemplo de respuesta (obtenida con el modelo del repositorio):
```json
{
  "id_prediccion": "085f17b5",
  "probabilidad": 0.015,
  "umbral": 0.182,
  "alerta": false,
  "mensaje": "Riesgo bajo: no se requiere acción inmediata.",
  "factores": [
    {
      "variable": "nomb_inst",
      "contribucion": -0.3686,
      "efecto": "disminuye el riesgo"
    },
    {
      "variable": "costo_proceso_titulacion",
      "contribucion": 0.3478,
      "efecto": "aumenta el riesgo"
    },
    {
      "variable": "cod_inst",
      "contribucion": -0.331,
      "efecto": "disminuye el riesgo"
    },
    {
      "variable": "dur_proceso_tit",
      "contribucion": -0.2842,
      "efecto": "disminuye el riesgo"
    },
    {
      "variable": "nivel_carrera_2",
      "contribucion": -0.2466,
      "efecto": "disminuye el riesgo"
    }
  ],
  "latencia_ms": 11.6
}
```

Para registrar el resultado real de una predicción (se usa el `id_prediccion` de la respuesta):
```json
{ "id_prediccion": "085f17b5", "cambio_real": 0 }
```

Cada predicción se registra en `registro_predicciones.csv` y cada resultado real en `registro_resultados.csv`, que alimentan el monitoreo.

## 8. Limitaciones y propuestas de mejora

Limitaciones (detalle en el informe, sección 5):

- Sin variables de rendimiento académico ni socioeconómicas, el modelo se apoya en la edad y en características del programa y de la institución.
- Desempeño desigual entre grupos: bueno en institutos profesionales y programas a distancia, deficiente en universidades, CFT y estudiantes jóvenes.
- Con 4 % de positivos, la mejora del F1-score de la versión 2 es modesta y comparable a la variabilidad entre particiones.
- Las redes neuronales no se reentrenaron con la versión 2 de las variables.
- La calibración produce probabilidades con escalones y no hay validación temporal (una sola cohorte, 2025).
- La versión local no incluye control de acceso.

Mejoras propuestas: incorporar variables académicas y socioeconómicas; reducir las diferencias entre grupos (umbrales o modelos por tipo de institución); reentrenar las redes con la versión 2, con validación cruzada y remuestreo; y desplegar la aplicación de forma segura (Docker y autenticación), con validación temporal y monitoreo con resultados reales.

## 9. Reproducibilidad

- Semilla fija (`random_state = 42`) en la partición, el balanceo, los modelos y la búsqueda.
- Las versiones exactas de las bibliotecas están fijadas en `api/requirements.txt` (por ejemplo, `fastapi==0.168.5`, `uvicorn==0.58.0`, `streamlit==1.69.0`, `xgboost==3.4.1` y `scikit-learn==1.6.1`).
- El historial de commits del repositorio registra el trabajo de cada integrante del grupo.
