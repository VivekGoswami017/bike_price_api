
from app import app

client = app.test_client()

listings = [
    {
        'age_years': 4,
        'km_driven': 32000,
        'engine_cc': 150,
        'owner_count': 1,
        'brand_tier': 2
    },
    {
        'age_years': 2,
        'km_driven': 15000,
        'engine_cc': 125,
        'owner_count': 1,
        'brand_tier': 3
    },
    {
        'age_years': 7,
        'km_driven': 50000,
        'engine_cc': 100,
        'owner_count': 2,
        'brand_tier': 1
    }
]

batch_response = client.post(
    '/predict_batch',
    json=listings
)

print("Batch Status:", batch_response.status_code)
print("Batch Response:", batch_response.json)

individual_predictions = []

for listing in listings:
    response = client.post('/predict', json=listing)
    individual_predictions.append(
        response.json['predicted_price_inr']
    )

print("Individual Predictions:", individual_predictions)

batch_predictions = batch_response.json['predicted_prices_inr']

print(
    "Batch and Individual Match:",
    batch_predictions == individual_predictions
)
response = client.post('/predict_batch', json=[])
print("Empty List Status:", response.status_code)

response = client.post('/predict_batch', json=listings * 34)
print("More Than 100 Status:", response.status_code)
