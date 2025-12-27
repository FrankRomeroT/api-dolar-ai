from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Cargamos el modelo que guardamos en el paso anterior
model = joblib.load('modelo_dolar.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    # Recibimos los datos desde n8n (en formato JSON)
    data = request.get_json()
    
    # Extraemos valores (n8n enviará dia, mes, anio, compra_ayer)
    dia = data['dia']
    mes = data['mes']
    anio = data['anio']
    compra_ayer = data['compra_ayer']
    
    # Calculamos las variables automáticas igual que en tu función
    fecha = pd.to_datetime(f"{anio}-{mes}-{dia}")
    dia_semana = fecha.dayofweek
    trimestre = (mes - 1) // 3 + 1
    es_fin_de_mes = 1 if dia >= 25 else 0

    # Creamos el DataFrame para el modelo
    input_df = pd.DataFrame({
        'DIA': [dia], 'MES': [mes], 'ANIO': [anio],
        'DIA_SEMANA': [dia_semana], 'TRIMESTRE': [trimestre],
        'ES_FIN_DE_MES': [es_fin_de_mes], 'COMPRA_AYER': [compra_ayer]
    })

    # Predecimos
    prediccion = model.predict(input_df)[0]

    # Devolvemos el resultado a n8n
    return jsonify({
        'fecha': f"{dia}/{mes}/{anio}",
        'prediccion': float(prediccion),
        'mensaje': 'Predicción exitosa'
    })

if __name__ == '__main__':
    app.run(port=5000, debug=True)