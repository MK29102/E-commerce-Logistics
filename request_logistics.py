import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "Warehouse_block": "A",
    "Mode_of_Shipment": "Ship",
    "Gender": "Male",
    "Discount_offered": 10,
    "Weight_in_gms": 500,
    "Customer_care_calls": 2,
    "Prior_purchases": 1,
    "Customer_rating": 4,
    "Cost_of_the_Product": 100,
    "Product_importance": "medium"
}

response = requests.post(url, json=data)
print(response.json())
