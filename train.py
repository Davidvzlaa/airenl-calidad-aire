"""
Entrenamiento del modelo: ¿La calidad del aire será MALA por partículas PM10?
Dataset: Concentraciones validadas de calidad del aire - Nuevo León 2022 (INECC, datos.gob.mx)
Categoría: Medio ambiente

Ejecutar:  python train.py
Genera:    modelo.pkl  y  datos_limpios.csv
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ARCHIVO = "nuevo_leon_013.csv"      # también acepta "nuevo_leon_013.zip"
UMBRAL_PM10 = 75                    # µg/m³ - límite NOM-025-SSA1-2014 (promedio 24 h)

# ---------------------------------------------------------------
# 1. Cargar datos (formato largo: una fila por contaminante y hora)
# ---------------------------------------------------------------
df = pd.read_csv(ARCHIVO, encoding="utf-8-sig")
print("Filas originales:", len(df))

# ---------------------------------------------------------------
# 2. Limpieza y transformación a formato ancho
#    (una fila = una estación en una fecha y hora, columnas = contaminantes)
# ---------------------------------------------------------------
estaciones = (df[["clave_estacion", "nombre_estacion"]]
              .drop_duplicates().set_index("clave_estacion")["nombre_estacion"].to_dict())

ancho = (df.pivot_table(index=["clave_estacion", "fecha", "hora"],
                        columns="clave_contaminante", values="valor")
           .reset_index())

ancho["fecha"] = pd.to_datetime(ancho["fecha"])
ancho["mes"] = ancho["fecha"].dt.month
ancho["dia_semana"] = ancho["fecha"].dt.dayofweek       # 0 = lunes
ancho["estacion"] = ancho["clave_estacion"].map(estaciones)

# Quitar filas incompletas y valores de error del sensor (>= 1000)
ancho = ancho.dropna(subset=["PM10", "CO", "NO2", "O3", "SO2"])
ancho = ancho[ancho["PM10"] < 1000]

# Variable objetivo (y): 1 = aire MALO (PM10 por encima del límite)
ancho["aire_malo"] = (ancho["PM10"] > UMBRAL_PM10).astype(int)

# Codificar estación como número
claves = sorted(estaciones)
ancho["estacion_cod"] = ancho["clave_estacion"].map({c: i for i, c in enumerate(claves)})

print("Filas limpias:", len(ancho))
print("Porcentaje de horas con aire malo: {:.1%}".format(ancho["aire_malo"].mean()))

# ---------------------------------------------------------------
# 3. Variables de entrada (X) y objetivo (y)
# ---------------------------------------------------------------
X_COLS = ["CO", "NO2", "O3", "SO2", "hora", "mes", "dia_semana", "estacion_cod"]
X = ancho[X_COLS]
y = ancho["aire_malo"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---------------------------------------------------------------
# 4. Entrenamiento
# ---------------------------------------------------------------
modelo = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=3,
                                random_state=42, n_jobs=-1)
modelo.fit(X_train, y_train)

# ---------------------------------------------------------------
# 5. Evaluación
# ---------------------------------------------------------------
pred = modelo.predict(X_test)
acc = accuracy_score(y_test, pred)
linea_base = 1 - y_test.mean()
print("\nAccuracy del modelo: {:.2%}".format(acc))
print("Línea base (adivinar siempre 'aire bueno'): {:.2%}".format(linea_base))
print("\nMatriz de confusión:\n", confusion_matrix(y_test, pred))
print("\n", classification_report(y_test, pred, target_names=["Bueno", "Malo"]))

# ---------------------------------------------------------------
# 6. Exportar modelo + metadatos y datos limpios para la app
# ---------------------------------------------------------------
paquete = {
    "modelo": modelo,
    "columnas": X_COLS,
    "claves_estacion": claves,
    "nombres_estacion": estaciones,
    "accuracy": acc,
    "linea_base": linea_base,
    "umbral_pm10": UMBRAL_PM10,
    "importancias": dict(zip(X_COLS, modelo.feature_importances_)),
}
joblib.dump(paquete, "modelo.pkl", compress=3)

cols_guardar = ["clave_estacion", "estacion", "fecha", "hora", "mes", "dia_semana",
                "CO", "NO2", "O3", "SO2", "PM10", "aire_malo"]
ancho[cols_guardar].to_csv("datos_limpios.csv", index=False)

print("\n✅ Guardados: modelo.pkl y datos_limpios.csv")
