import numpy as np
import pandas as pd

ORDEN_RUMBOS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
ANGULO_RUMBO = {'N': 0.0,
 'NNE': 22.5,
 'NE': 45.0,
 'ENE': 67.5,
 'E': 90.0,
 'ESE': 112.5,
 'SE': 135.0,
 'SSE': 157.5,
 'S': 180.0,
 'SSW': 202.5,
 'SW': 225.0,
 'WSW': 247.5,
 'W': 270.0,
 'WNW': 292.5,
 'NW': 315.0,
 'NNW': 337.5}
COLS_MEDIDAS = ['MinTemp',
 'MaxTemp',
 'Rainfall',
 'Evaporation',
 'Sunshine',
 'WindGustSpeed',
 'WindSpeed9am',
 'WindSpeed3pm',
 'Humidity9am',
 'Humidity3pm',
 'Pressure9am',
 'Pressure3pm',
 'Cloud9am',
 'Cloud3pm',
 'Temp9am',
 'Temp3pm']
COLS_VIENTO = ['WindGustDir', 'WindDir9am', 'WindDir3pm']
COLS_NUBES = ['Cloud9am', 'Cloud3pm']
COORDENADAS = {'Adelaide': (-34.93, 138.6),
 'Albany': (-35.02, 117.88),
 'Albury': (-36.08, 146.92),
 'AliceSprings': (-23.7, 133.88),
 'BadgerysCreek': (-33.88, 150.74),
 'Ballarat': (-37.56, 143.85),
 'Bendigo': (-36.76, 144.28),
 'Brisbane': (-27.47, 153.03),
 'Cairns': (-16.92, 145.77),
 'Canberra': (-35.28, 149.13),
 'Cobar': (-31.5, 145.83),
 'CoffsHarbour': (-30.3, 153.11),
 'Dartmoor': (-37.92, 141.27),
 'Darwin': (-12.46, 130.84),
 'GoldCoast': (-28.02, 153.4),
 'Hobart': (-42.88, 147.33),
 'Katherine': (-14.47, 132.26),
 'Launceston': (-41.44, 147.14),
 'Melbourne': (-37.81, 144.96),
 'MelbourneAirport': (-37.67, 144.84),
 'Mildura': (-34.19, 142.16),
 'Moree': (-29.47, 149.84),
 'MountGambier': (-37.83, 140.78),
 'MountGinini': (-35.53, 148.77),
 'Newcastle': (-32.93, 151.78),
 'Nhil': (-36.33, 141.65),
 'NorahHead': (-33.28, 151.57),
 'NorfolkIsland': (-29.04, 167.95),
 'Nuriootpa': (-34.47, 138.99),
 'PearceRAAF': (-31.67, 116.02),
 'Penrith': (-33.75, 150.69),
 'Perth': (-31.95, 115.86),
 'PerthAirport': (-31.94, 115.97),
 'Portland': (-38.34, 141.6),
 'Richmond': (-33.6, 150.75),
 'Sale': (-38.1, 147.07),
 'SalmonGums': (-32.98, 121.64),
 'Sydney': (-33.87, 151.21),
 'SydneyAirport': (-33.94, 151.17),
 'Townsville': (-19.26, 146.82),
 'Tuggeranong': (-35.42, 149.07),
 'Uluru': (-25.34, 131.04),
 'WaggaWagga': (-35.12, 147.37),
 'Walpole': (-34.98, 116.73),
 'Watsonia': (-37.71, 145.08),
 'Williamtown': (-32.8, 151.84),
 'Witchcliffe': (-34.03, 115.1),
 'Wollongong': (-34.43, 150.89),
 'Woomera': (-31.2, 136.82)}


def crear_variables(df):
    salida = df[COLS_MEDIDAS].copy()
    salida[COLS_NUBES] = salida[COLS_NUBES].where(salida[COLS_NUBES] <= 8)
    salida["RainToday"] = df["RainToday"].map({"No": 0, "Yes": 1})
    for col in COLS_VIENTO:
        radianes = np.deg2rad(df[col].map(ANGULO_RUMBO))
        salida[f"{col}_sin"] = np.sin(radianes)
        salida[f"{col}_cos"] = np.cos(radianes)
    mes = pd.to_datetime(df["Date"]).dt.month
    salida["Month_sin"] = np.sin(2 * np.pi * mes / 12)
    salida["Month_cos"] = np.cos(2 * np.pi * mes / 12)
    salida["Latitud"] = df["Location"].map(lambda e: COORDENADAS.get(e, (np.nan, np.nan))[0])
    salida["Longitud"] = df["Location"].map(lambda e: COORDENADAS.get(e, (np.nan, np.nan))[1])
    return salida
