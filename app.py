
from flask import Flask, jsonify, request
import joblib
import os
import pandas as pd

app = Flask(__name__)

model_path = os.path.join(
    os.path.dirname(__file__),
    'models',
    'bike_price_v1.joblib'
)

model = joblib.load(model_path)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_version': 'v1'
    })

@app.route('/predict', methods=['POST'])
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({'error': 'Invalid JSON body'}), 400

    required_fields = [
        'age_years',
        'km_driven',
        'engine_cc',
        'owner_count',
        'brand_tier'
    ]

    for field in required_fields:

        if field not in data:
            return jsonify({
                'error': f'Missing field: {field}'
            }), 400

        try:
            data[field] = float(data[field])

        except (ValueError, TypeError):
            return jsonify({
                'error': f'Invalid value: {field}'
            }), 400

    if not 0 <= data['age_years'] <= 30:
        return jsonify({
            'error': 'age_years must be between 0 and 30'
        }), 400

    if data['km_driven'] < 0:
        return jsonify({
            'error': 'km_driven cannot be negative'
        }), 400

    input_data = pd.DataFrame([{
        'age_years': data['age_years'],
        'km_driven': data['km_driven'],
        'engine_cc': data['engine_cc'],
        'owner_count': data['owner_count'],
        'brand_tier': data['brand_tier']
    }])

    
    prediction = model.predict(input_data)[0]

    return jsonify({
        'predicted_price_inr': round(float(prediction)),
        'model_version': 'v1'
    })

@app.route('/predict_batch', methods=['POST'])
def predict_batch():

    data = request.get_json(silent=True)

    if not isinstance(data, list) or len(data) == 0:
        return jsonify({
            'error': 'Input must be a non-empty JSON list'
        }), 400

    if len(data) > 100:
        return jsonify({
            'error': 'Maximum 100 listings allowed'
        }), 400

    required_fields = [
        'age_years',
        'km_driven',
        'engine_cc',
        'owner_count',
        'brand_tier'
    ]

    predictions = []

    for item in data:

        if not isinstance(item, dict):
            return jsonify({
                'error': 'Each listing must be a JSON object'
            }), 400

        for field in required_fields:

            if field not in item:
                return jsonify({
                    'error': f'Missing field: {field}'
                }), 400

            try:
                item[field] = float(item[field])

            except (ValueError, TypeError):
                return jsonify({
                    'error': f'Invalid value: {field}'
                }), 400

        if not 0 <= item['age_years'] <= 30:
            return jsonify({
                'error': 'Invalid age_years'
            }), 400

        if item['km_driven'] < 0:
            return jsonify({
                'error': 'Negative km_driven'
            }), 400

        input_data = pd.DataFrame([{
            field: item[field] for field in required_fields
        }])

        prediction = model.predict(input_data)[0]

        predictions.append(round(float(prediction)))

    return jsonify({
        'predicted_prices_inr': predictions,
        'model_version': 'v1'
    })


if __name__ == '__main__':
    app.run(port=5000)
