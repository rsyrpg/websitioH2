import pickle
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)

# Cargar tu modelo de IA
with open("hydrogen_ai_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Vector con las características en el MISMO ORDEN de tu entrenamiento
    x = np.array([[
        data["Material_Class_Encoded"],
        data["Hydrogen_Weight_Percent"],
        data["Heat_of_Formation_kJperMolH2"],
        data["Temperature_oC"],
        data["Pressure_Atmospheres_Absolute"],
        data["Entropy_of_Formation_JperMolH2perK"],
        data["Equilibrium_Pressure_25C"],
        data["LnEquilibrium_Pressure_25C"],
        data["HtoM"]
    ]])

    pred = model.predict(x)[0]

    return jsonify({"Good_Material": int(pred)})
