from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# 👇 ENDPOINT DE VIDA (OBLIGATORIO)
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "api-dolar-ai",
        "uptime": "alive"
    })

# Cargamos el modelo
model = joblib.load('modelo_dolar.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    dia = data['dia']
    mes = data['mes']
    anio = data['anio']
    compra_ayer = data['compra_ayer']
    
    fecha = pd.to_datetime(f"{anio}-{mes}-{dia}")
    dia_semana = fecha.dayofweek
    trimestre = (mes - 1) // 3 + 1
    es_fin_de_mes = 1 if dia >= 25 else 0

    input_df = pd.DataFrame({
        'DIA': [dia],
        'MES': [mes],
        'ANIO': [anio],
        'DIA_SEMANA': [dia_semana],
        'TRIMESTRE': [trimestre],
        'ES_FIN_DE_MES': [es_fin_de_mes],
        'COMPRA_AYER': [compra_ayer]
    })

    prediccion = model.predict(input_df)[0]

    return jsonify({
        'fecha': f"{dia}/{mes}/{anio}",
        'prediccion': float(prediccion),
        'mensaje': 'Predicción exitosa'
    })

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
