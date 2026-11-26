# 🌫️ AireNL: Predicción de mala calidad del aire en Monterrey

**Categoría datos.gob.mx:** Medio ambiente
**Dataset:** Concentraciones validadas de calidad del aire, Nuevo León 2022 (INECC)

## Problema
Las partículas PM10 dañan la salud respiratoria. El modelo predice si en una estación y hora dadas
el PM10 superará **75 µg/m³** (límite NOM-025-SSA1-2014), usando contaminantes que se miden al mismo tiempo.

## Variables
| Tipo | Variables |
|---|---|
| Entrada (X) | CO, NO₂, O₃, SO₂, hora, mes, día de la semana, estación |
| Objetivo (y) | `aire_malo` (1 si PM10 > 75 µg/m³, 0 si no) |

## Modelo
RandomForestClassifier: **accuracy ≈ 85%** (línea base, adivinar siempre "bueno": 76%), con 106,064 horas-estación.

## Cómo correrlo en tu computadora
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train.py          # genera modelo.pkl y datos_limpios.csv
streamlit run app.py
```

## Despliegue
1. Sube a GitHub: `app.py`, `train.py`, `modelo.pkl`, `datos_limpios.csv`, `requirements.txt`, `README.md`, `.gitignore`, `nuevo_leon_013.zip`
2. share.streamlit.io → New app → elige el repo → `app.py`
3. Advanced settings → Secrets → `GROQ_API_KEY = "tu_clave"`
