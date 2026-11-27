"""
App Streamlit: Predicción de mala calidad del aire (PM10) en el Área Metropolitana de Monterrey
Datos: INECC - datos.gob.mx (Categoría: Medio ambiente) | Modelo: RandomForest (scikit-learn)
IA: Groq API con detección dinámica de modelo

Ejecutar local:  streamlit run app.py
"""
import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AireNL • Predicción de calidad del aire", page_icon="🌫️", layout="wide")

DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]


# ------------------------------------------------------------------
# Carga de modelo y datos
# ------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo.pkl")


@st.cache_data
def cargar_datos():
    return pd.read_csv("datos_limpios.csv", parse_dates=["fecha"])


paq = cargar_modelo()
modelo = paq["modelo"]
datos = cargar_datos()
UMBRAL = paq["umbral_pm10"]

# ------------------------------------------------------------------
# Encabezado
# ------------------------------------------------------------------
st.title("🌫️ AireNL: ¿Habrá mala calidad del aire?")
st.caption("Predicción de horas con PM10 por encima de {} µg/m³ (NOM-025-SSA1-2014) en las 15 estaciones "
           "del Sistema de Monitoreo de Nuevo León • Datos 2022 del INECC vía datos.gob.mx".format(UMBRAL))

# ------------------------------------------------------------------
# Controles del usuario (barra lateral)
# ------------------------------------------------------------------
st.sidebar.header("⚙️ Condiciones a evaluar")

if st.sidebar.button("🎲 Cargar una hora real al azar"):
    st.session_state["muestra"] = datos.sample(1).iloc[0].to_dict()
m = st.session_state.get("muestra", {})

claves = paq["claves_estacion"]
nombres = paq["nombres_estacion"]
idx_est = claves.index(m["clave_estacion"]) if m else 0
clave = st.sidebar.selectbox("Estación de monitoreo", claves, index=idx_est,
                             format_func=lambda c: f"{nombres[c]} ({c})")

mes = st.sidebar.selectbox("Mes", range(1, 13), index=int(m.get("mes", 1)) - 1,
                           format_func=lambda x: MESES[x - 1])
dia = st.sidebar.selectbox("Día de la semana", range(7), index=int(m.get("dia_semana", 0)),
                           format_func=lambda x: DIAS[x])
hora = st.sidebar.slider("Hora del día", 1, 24, int(m.get("hora", 8)))

st.sidebar.subheader("Contaminantes medidos")


def control(col, etiqueta, paso, fmt):
    q99 = float(datos[col].quantile(0.99))
    default = float(m.get(col, datos[col].median()))
    return st.sidebar.slider(etiqueta, 0.0, round(q99 * 1.2, 3), min(default, q99 * 1.2), step=paso, format=fmt)


co = control("CO", "CO - Monóxido de carbono (ppm)", 0.01, "%.2f")
no2 = control("NO2", "NO₂ - Dióxido de nitrógeno (ppm)", 0.001, "%.3f")
o3 = control("O3", "O₃ - Ozono (ppm)", 0.001, "%.3f")
so2 = control("SO2", "SO₂ - Dióxido de azufre (ppm)", 0.001, "%.3f")

# ------------------------------------------------------------------
# Predicción
# ------------------------------------------------------------------
entrada = pd.DataFrame([{
    "CO": co, "NO2": no2, "O3": o3, "SO2": so2, "hora": hora, "mes": mes,
    "dia_semana": dia, "estacion_cod": claves.index(clave),
}])[paq["columnas"]]

pred = int(modelo.predict(entrada)[0])
prob_malo = float(modelo.predict_proba(entrada)[0][1])
est_datos = datos[datos["clave_estacion"] == clave]
pct_malo_est = est_datos["aire_malo"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicción", "🔴 AIRE MALO" if pred else "🟢 Aire aceptable")
c2.metric("Probabilidad de aire malo", f"{prob_malo:.1%}")
c3.metric("Precisión del modelo", f"{paq['accuracy']:.1%}",
          delta=f"+{paq['accuracy'] - paq['linea_base']:.1%} vs. adivinar")
c4.metric(f"Horas malas en {nombres[clave]} (2022)", f"{pct_malo_est:.1%}")

st.progress(prob_malo, text=f"Riesgo estimado: {prob_malo:.0%}")

if m and "PM10" in m:
    real = "MALO" if m["PM10"] > UMBRAL else "aceptable"
    st.info(f"Caso real cargado: {nombres[m['clave_estacion']]}, {m['fecha']:%d/%m/%Y} a las {int(m['hora'])}:00 h • "
            f"PM10 medido = {m['PM10']:.0f} µg/m³ → el aire realmente fue **{real}**.")

# ------------------------------------------------------------------
# Gráficas
# ------------------------------------------------------------------
st.divider()
g1, g2 = st.columns(2)

with g1:
    st.subheader(f"PM10 promedio por hora • {nombres[clave]}")
    por_hora = est_datos.groupby("hora")["PM10"].mean().to_frame("PM10 promedio")
    por_hora["Límite NOM"] = UMBRAL
    st.line_chart(por_hora, y_label="µg/m³", x_label="Hora del día")

with g2:
    st.subheader("% de horas con aire malo por mes (todas las estaciones)")
    por_mes = (datos.groupby("mes")["aire_malo"].mean().mul(100).round(1)
               .rename("% de horas").reset_index())
    por_mes["Mes"] = por_mes["mes"].map(lambda i: MESES[i - 1][:3])
    # Altair con orden explícito: st.bar_chart ordena las etiquetas alfabéticamente (Abr, Ago, Dic...)
    st.altair_chart(alt.Chart(por_mes).mark_bar().encode(
        x=alt.X("Mes:N", sort=[m[:3] for m in MESES], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("% de horas:Q"),
        tooltip=["Mes", "% de horas"]), width="stretch")

g3, g4 = st.columns(2)
with g3:
    st.subheader("¿Qué variables pesan más en el modelo?")
    imp = (pd.Series(paq["importancias"]).mul(100).round(1)
           .rename("Importancia (%)").rename_axis("Variable").reset_index())
    imp["Variable"] = imp["Variable"].replace({"estacion_cod": "estación", "dia_semana": "día semana"})
    st.altair_chart(alt.Chart(imp).mark_bar().encode(
        x=alt.X("Importancia (%):Q"),
        y=alt.Y("Variable:N", sort="-x", title=None),
        tooltip=["Variable", "Importancia (%)"]), width="stretch")

with g4:
    st.subheader("Ranking de estaciones (% horas malas)")
    rank = (datos.groupby("estacion")["aire_malo"].mean().mul(100).round(1)
            .rename("% de horas").rename_axis("Estación").reset_index())
    st.altair_chart(alt.Chart(rank).mark_bar().encode(
        x=alt.X("% de horas:Q"),
        y=alt.Y("Estación:N", sort="-x", title=None),
        tooltip=["Estación", "% de horas"]), width="stretch")

# ------------------------------------------------------------------
# Groq API: recomendaciones estratégicas
# ------------------------------------------------------------------
st.divider()
st.header("🤖 Recomendaciones estratégicas con IA (Groq)")


@st.cache_data(ttl=3600, show_spinner=False)
def modelos_groq_disponibles(api_key):
    """Detección dinámica: consulta qué modelos de chat están activos en Groq ahora mismo."""
    from groq import Groq
    excluir = ("whisper", "tts", "guard", "playai", "orpheus", "distil", "compound", "prompt")
    ids = [x.id for x in Groq(api_key=api_key).models.list().data
           if getattr(x, "active", True) and not any(e in x.id.lower() for e in excluir)]
    preferencia = ("llama-3.3-70b", "gpt-oss-120b", "llama-4", "llama", "gpt-oss", "qwen")
    return sorted(ids, key=lambda i: next((n for n, p in enumerate(preferencia) if p in i), 99))


try:
    api_key = st.secrets.get("GROQ_API_KEY", None)
except Exception:          # no existe secrets.toml
    api_key = None
if not api_key:
    st.warning("Falta la clave `GROQ_API_KEY` en los *secrets* de Streamlit.")
else:
    try:
        lista = modelos_groq_disponibles(api_key)
    except Exception as e:
        lista = []
        st.error(f"No se pudo consultar Groq: {e}")

    if lista:
        modelo_llm = st.selectbox("Modelo activo detectado en Groq", lista, index=0)
        publico = st.radio("Dirigir recomendaciones a:",
                           ["Gobierno estatal / Protección Civil", "Escuelas y padres de familia",
                            "Industria y empresas", "Población general"], horizontal=True)

        if st.button("✨ Generar recomendaciones", type="primary"):
            prompt = f"""Eres un especialista en salud ambiental y políticas públicas en México.
Un modelo de Machine Learning (precisión {paq['accuracy']:.0%}) entrenado con datos oficiales del INECC
predice la calidad del aire en el Área Metropolitana de Monterrey, Nuevo León.

Escenario evaluado:
- Estación: {nombres[clave]} | {MESES[mes - 1]}, {DIAS[dia]}, {hora}:00 h
- CO {co:.2f} ppm, NO2 {no2:.3f} ppm, O3 {o3:.3f} ppm, SO2 {so2:.3f} ppm
- Predicción: {'AIRE MALO' if pred else 'aire aceptable'} (probabilidad de PM10 > {UMBRAL} µg/m³: {prob_malo:.0%})
- En 2022 esta estación tuvo {pct_malo_est:.0%} de horas con PM10 por encima del límite.

Dirigido a: {publico}.
Da en español:
1. Un diagnóstico breve del riesgo (2 líneas).
2. Cinco recomendaciones estratégicas concretas y viables, con enfoque de impacto social y grupos vulnerables
   (niñas y niños, adultos mayores, personas con asma).
3. Un indicador para medir si las acciones funcionan.
Sé claro y conciso, usa viñetas."""
            with st.spinner(f"Consultando {modelo_llm}..."):
                try:
                    from groq import Groq
                    resp = Groq(api_key=api_key).chat.completions.create(
                        model=modelo_llm, temperature=0.6, max_tokens=900,
                        messages=[{"role": "user", "content": prompt}])
                    st.markdown(resp.choices[0].message.content)
                    st.caption(f"Generado por {modelo_llm} vía Groq API")
                except Exception as e:
                    st.error(f"Error al generar: {e}")
    elif api_key:
        st.warning("Groq no devolvió modelos de chat disponibles.")

st.divider()
st.caption("Fuente: INECC, Concentraciones validadas de calidad del aire, Nuevo León 2022 • datos.gob.mx • "
           "Proyecto Final ISOF CLASS")
