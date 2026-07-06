# ==========================================================
# App de Streamlit: Predicción de Retraso de Vuelos
# Correr con: streamlit run app_streamlit.py
# Requiere la carpeta 'api_artifacts' completa en el mismo directorio
# ==========================================================

import streamlit as st
import pandas as pd
import joblib
import airportsdata
from datetime import date

st.set_page_config(page_title="Predicción de Retraso de Vuelos", page_icon="✈️", layout="centered")

ARTIFACTS = "api_artifacts"

# Diccionario offline IATA -> {name, city, subd, country, ...}
AIRPORTS_INFO = airportsdata.load('IATA')


def etiqueta_aeropuerto(codigo: str) -> str:
    """Convierte 'LGA' en 'LGA - LaGuardia Airport, New York' para mostrar en los selectbox."""
    info = AIRPORTS_INFO.get(codigo)
    if not info:
        return codigo
    nombre = info.get('name', '')
    ciudad = info.get('city', '')
    if nombre and ciudad:
        return f"{codigo} - {nombre}, {ciudad}"
    elif nombre:
        return f"{codigo} - {nombre}"
    return codigo


@st.cache_resource
def cargar_artefactos():
    modelo = joblib.load(f"{ARTIFACTS}/modelo_final.joblib")
    mapeos = joblib.load(f"{ARTIFACTS}/category_mappings.joblib")
    feature_columns = joblib.load(f"{ARTIFACTS}/feature_columns.joblib")
    onehot_columns = joblib.load(f"{ARTIFACTS}/onehot_columns.joblib")

    tabla_dep_delay = pd.read_parquet(f"{ARTIFACTS}/lookup_dep_delay.parquet")
    fallback_aerolinea_mes = pd.read_parquet(f"{ARTIFACTS}/lookup_dep_delay_fallback.parquet")
    fallback_dep_delay_global = joblib.load(f"{ARTIFACTS}/lookup_dep_delay_global.joblib")

    tabla_ruta = pd.read_parquet(f"{ARTIFACTS}/lookup_ruta.parquet")
    fallback_ruta = joblib.load(f"{ARTIFACTS}/lookup_ruta_fallback.joblib")

    tabla_clima = pd.read_parquet(f"{ARTIFACTS}/lookup_clima.parquet")
    fallback_clima_mes = pd.read_parquet(f"{ARTIFACTS}/lookup_clima_fallback.parquet")

    aerolineas = joblib.load(f"{ARTIFACTS}/lista_aerolineas.joblib")
    aeropuertos = joblib.load(f"{ARTIFACTS}/lista_aeropuertos.joblib")

    return dict(
        modelo=modelo, mapeos=mapeos, feature_columns=feature_columns, onehot_columns=onehot_columns,
        tabla_dep_delay=tabla_dep_delay, fallback_aerolinea_mes=fallback_aerolinea_mes,
        fallback_dep_delay_global=fallback_dep_delay_global,
        tabla_ruta=tabla_ruta, fallback_ruta=fallback_ruta,
        tabla_clima=tabla_clima, fallback_clima_mes=fallback_clima_mes,
        aerolineas=aerolineas, aeropuertos=aeropuertos,
    )


A = cargar_artefactos()

# ---------------- Interfaz ----------------
st.markdown("## ✈️ Predicción de Retraso de Vuelos")
st.caption(
    "Ingresa los datos que conoces de tu vuelo y el sistema estimará la probabilidad de "
    "retraso al llegar, basado en patrones históricos de vuelos, aerolíneas, rutas y clima en EE. UU."
)
st.divider()

col1, col2 = st.columns(2)
with col1:
    airline = st.selectbox("Aerolínea", A['aerolineas'])
    origen = st.selectbox("Aeropuerto de origen", A['aeropuertos'], format_func=etiqueta_aeropuerto)
with col2:
    dep_time_label = st.selectbox("Franja horaria de salida", ["Morning", "Afternoon", "Evening", "Night"])
    opciones_destino = [a for a in A['aeropuertos'] if a != origen]
    destino = st.selectbox("Aeropuerto de destino", opciones_destino, format_func=etiqueta_aeropuerto)

fecha = st.date_input("Fecha del vuelo", value=date.today())


# ---------------- Funciones de búsqueda con fallback ----------------
def buscar_dep_delay(airline, origen, mes):
    t = A['tabla_dep_delay']
    fila = t[(t['Airline'] == airline) & (t['Dep_Airport'] == origen) & (t['month'] == mes)]
    if not fila.empty:
        return fila['dep_delay_promedio'].iloc[0]
    f = A['fallback_aerolinea_mes']
    fila2 = f[(f['Airline'] == airline) & (f['month'] == mes)]
    if not fila2.empty:
        return fila2['dep_delay_promedio'].iloc[0]
    return A['fallback_dep_delay_global']


def buscar_ruta(origen, destino):
    t = A['tabla_ruta']
    fila = t[(t['Dep_Airport'] == origen) & (t['Arr_Airport'] == destino)]
    if not fila.empty:
        return fila.iloc[0]
    return A['fallback_ruta']


def buscar_clima(aeropuerto, mes):
    t = A['tabla_clima']
    fila = t[(t['airport_id'] == aeropuerto) & (t['month'] == mes)]
    if not fila.empty:
        return fila.iloc[0]
    f = A['fallback_clima_mes']
    fila2 = f[f['month'] == mes]
    return fila2.iloc[0]


# ---------------- Botón de predicción ----------------
if st.button("🔮 Predecir retraso", use_container_width=True):
    mes = fecha.month
    dia_semana = fecha.isoweekday()  # 1=lunes ... 7=domingo

    dep_delay_est = buscar_dep_delay(airline, origen, mes)
    ruta = buscar_ruta(origen, destino)
    clima_origen = buscar_clima(origen, mes)
    clima_destino = buscar_clima(destino, mes)

    fila = {}
    fila['Dep_Airport'] = A['mapeos']['Dep_Airport'].get(origen, -1)
    fila['Arr_Airport'] = A['mapeos']['Arr_Airport'].get(destino, -1)
    fila['Model'] = A['mapeos']['Model'].get(ruta['model_frecuente'], -1)
    fila['Manufacturer'] = A['mapeos']['Manufacturer'].get(ruta['manufacturer_frecuente'], -1)

    for col_dummy in A['onehot_columns']['Airline_']:
        fila[col_dummy] = 1 if col_dummy == f"Airline_{airline}" else 0
    for col_dummy in A['onehot_columns']['Distance_type_']:
        fila[col_dummy] = 1 if col_dummy == f"Distance_type_{ruta['distance_type_frecuente']}" else 0
    for col_dummy in A['onehot_columns']['DepTime_label_']:
        fila[col_dummy] = 1 if col_dummy == f"DepTime_label_{dep_time_label}" else 0

    fila['Day_Of_Week'] = dia_semana
    fila['Dep_Delay'] = dep_delay_est
    fila['Flight_Duration'] = ruta['flight_duration_promedio']
    fila['Aicraft_age'] = ruta['aircraft_age_promedio']

    for prefijo, serie_clima in [('dep_', clima_origen), ('arr_', clima_destino)]:
        for var in ['tavg', 'tmin', 'tmax', 'prcp', 'snow', 'wdir', 'wspd', 'pres']:
            fila[f'{prefijo}{var}'] = serie_clima[var]

    df_fila = pd.DataFrame([fila])
    for col in A['feature_columns']:
        if col not in df_fila.columns:
            df_fila[col] = 0
    df_fila = df_fila[A['feature_columns']]

    prob = A['modelo'].predict_proba(df_fila)[0, 1]

    st.divider()
    if prob >= 0.5:
        st.error(f"⚠️ Alta probabilidad de retraso: **{prob*100:.1f}%**")
    else:
        st.success(f"✅ Baja probabilidad de retraso: **{prob*100:.1f}%**")

    with st.expander("Ver estimaciones usadas en esta predicción"):
        st.write(f"- Retraso de salida estimado (histórico {airline}/{etiqueta_aeropuerto(origen)}, mes {mes}): {dep_delay_est:.1f} min")
        st.write(f"- Duración de vuelo estimada: {ruta['flight_duration_promedio']:.0f} min")
        st.write(f"- Modelo de aeronave típico en esta ruta: {ruta['model_frecuente']}")
        st.write(f"- Clima promedio en {etiqueta_aeropuerto(origen)} (mes {mes}): {clima_origen['tavg']:.1f}°C, "
                  f"precipitación {clima_origen['prcp']:.1f}mm")
        st.write(f"- Clima promedio en {etiqueta_aeropuerto(destino)} (mes {mes}): {clima_destino['tavg']:.1f}°C, "
                  f"precipitación {clima_destino['prcp']:.1f}mm")

    st.caption(
        "⚠️ Estimación basada en promedios históricos de clima y operación para esta ruta/aerolínea/mes "
        "— no es un pronóstico meteorológico en tiempo real ni el retraso de salida real del vuelo."
    )
