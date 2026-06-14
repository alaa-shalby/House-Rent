from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# تحميل الموديلات والملفات
model = joblib.load('model.pkl')
encoder = joblib.load('encoder.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            data = {
                'BHK': [int(request.form['BHK'])],
                'Size': [float(request.form['Size'])],
                'Floor': [request.form['Floor']],
                'Area Type': [request.form['Area_Type']],
                'Area Locality': [request.form['Area_Locality']],
                'City': [request.form['City']],
                'Furnishing Status': [request.form['Furnishing_Status']],
                'Tenant Preferred': [request.form['Tenant_Preferred']],
                'Bathroom': [int(request.form['Bathroom'])]
            }
            
            cols_order = ['BHK', 'Size', 'Floor', 'Area Type', 'Area Locality', 'City', 'Furnishing Status', 'Tenant Preferred', 'Bathroom']
            df_input = pd.DataFrame(data)[cols_order]

            cat_cols = ['Floor', 'Area Type', 'Area Locality', 'City', 'Furnishing Status', 'Tenant Preferred']
            df_input[cat_cols] = encoder.transform(df_input[cat_cols].values)
            
            df_input_scaled = scaler.transform(df_input.values)

            prediction = model.predict(df_input_scaled)[0]
            
            real_price = np.expm1(prediction)
            
            final_result = round(float(real_price), 2)
            
            return render_template('index.html', prediction_text=f'Estimated Rent: ${final_result:,}')

        except Exception as e:
            return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)