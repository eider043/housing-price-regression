import pandas as pd
from sklearn.datasets import fetch_california_housing

def load_data():
    """
    Carga el dataset de vivienda.
    Retorna un DataFrame con features y target.
    """
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame
    df.rename(columns={"MedHouseVal": "Price"}, inplace=True)
    df.to_csv("../data/housing.csv", index=False)
    print(f"Dataset cargado: {df.shape[0]} registros, {df.shape[1]} columnas")
    return df