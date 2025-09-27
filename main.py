# main.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np
import warnings

# Suppress FutureWarnings from scikit-learn
warnings.filterwarnings('ignore', category=FutureWarning)

# Inisialisasi aplikasi FastAPI
app = FastAPI()

# Definisikan Pydantic model untuk input data
# Kolom-kolom harus sesuai dengan input mentah sebelum preprocessing di notebook
class PredictionInput(BaseModel):
    Gender: str
    Age: int # Asumsi 'years' sudah dihilangkan dan input adalah integer
    Height: float
    Weight: float
    family_history_with_overweight: str
    FAVC: str
    FCVC: float
    NCP: float
    CAEC: str
    SMOKE: str
    CH2O: float
    SCC: str
    FAF: float
    TUE: float
    CALC: str
    MTRANS: str

# Muat semua objek yang disimpan
try:
    with open("xgboost_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        label_encoders = pickle.load(f)
    with open("ohe_mtrans.pkl", "rb") as f:
        ohe_mtrans = pickle.load(f)
    with open("obesity_mapping.pkl", "rb") as f:
        obesity_mapping = pickle.load(f)

    # --- PENTING: Anda harus menyimpan numerical_scaler.pkl dari notebook Anda ---
    with open("numerical_scaler.pkl", "rb") as f:
        numerical_scaler = pickle.load(f)

    print("All models, encoders, and scaler loaded successfully!")
except FileNotFoundError as e:
    raise RuntimeError(f"Required file not found. Ensure all .pkl files are in the 'app/' directory. Missing: {e.filename}")
except Exception as e:
    raise RuntimeError(f"Error loading required files: {e}")

# Inverse mapping untuk hasil prediksi
inverse_obesity_mapping = {v: k for k, v in obesity_mapping.items()}

# Definisikan endpoint root
@app.get("/")
async def read_root():
    return {"message": "Welcome to the Obesity Prediction API! Visit /docs for API documentation."}

# Definisikan endpoint prediksi
@app.post("/predict")
async def predict_obesity(data: PredictionInput):
    try:
        # Konversi data input dari Pydantic model ke DataFrame
        input_df = pd.DataFrame([data.dict()])

        # --- Mulai Preprocessing sesuai Modep_UAS.ipynb ---

        # 1. Rename columns (jika diperlukan, berdasarkan format input)
        # Asumsi kolom di Pydantic model sudah sesuai dengan kebutuhan setelah rename di notebook.
        # Jika tidak, Anda bisa menambahkan:
        input_df.columns = input_df.columns.str.replace(' ', '_')

        # 2. Imputasi nilai kosong (FCVC dan MTRANS) - TIDAK DIBUTUHKAN di API
        # Karena BaseModel memastikan semua input ada, tidak akan ada NaN.

        # 3. Label Encoding untuk kolom binary/ordinal
        binary_ordinal_cols = [
            'Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 'SCC',
            'CAEC', 'CALC'
        ]
        for col in binary_ordinal_cols:
            # Gunakan label_encoders yang sudah dimuat
            if col in label_encoders:
                # Transformasi data baru. Gunakan .astype(str) untuk konsistensi.
                input_df[col] = label_encoders[col].transform(input_df[col].astype(str))
            else:
                raise HTTPException(status_code=500, detail=f"LabelEncoder for column '{col}' not found. Please check your label_encoders.pkl.")

        # 4. One-Hot Encoding untuk 'MTRANS'
        mtrans_data = ohe_mtrans.transform(input_df[['MTRANS']])
        mtrans_cols = ohe_mtrans.get_feature_names_out(['MTRANS'])
        mtrans_df = pd.DataFrame(mtrans_data, columns=mtrans_cols, index=input_df.index)

        # Gabungkan hasil OHE dan hapus kolom 'MTRANS' asli
        input_df = pd.concat([input_df.drop(columns='MTRANS'), mtrans_df], axis=1)

        # 5. Scaling fitur numerik (menggunakan numerical_scaler yang dimuat)
        numeric_features = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
        # Pastikan kolom-kolom ini ada di input_df setelah encoding lainnya
        input_df[numeric_features] = numerical_scaler.transform(input_df[numeric_features])

        # Pastikan semua kolom berjenis float64
        input_df = input_df.astype(float)

        # 6. Pastikan urutan kolom sesuai dengan saat pelatihan model
        # Dapatkan urutan kolom dari x_train_enc setelah semua preprocessing di notebook
        # Ini harus sesuai dengan fitur yang dilatih oleh model XGBoost.
        # Anda bisa print x_train_enc.columns.tolist() di notebook untuk mendapatkan urutan yang benar.
        # Berdasarkan notebook, urutan kolom setelah semua preprocessing adalah:
        # 'Gender', 'Age', 'Height', 'Weight', 'family_history_with_overweight', 'FAVC', 'FCVC',
        # 'NCP', 'CAEC', 'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC',
        # 'MTRANS_Bike', 'MTRANS_Motorbike', 'MTRANS_Public_Transportation', 'MTRANS_Walking'
        final_feature_order = [
            'Gender', 'Age', 'Height', 'Weight', 'family_history_with_overweight',
            'FAVC', 'FCVC', 'NCP', 'CAEC', 'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC',
            'MTRANS_Bike', 'MTRANS_Motorbike', 'MTRANS_Public_Transportation', 'MTRANS_Walking'
        ]
        input_data_for_prediction = input_df[final_feature_order]

        # Lakukan prediksi
        prediction = model.predict(input_data_for_prediction)

        # Mapping hasil prediksi numerik ke label string
        predicted_class_id = int(prediction[0])
        predicted_label = inverse_obesity_mapping.get(predicted_class_id, "Unknown Class")

        return {"prediction": predicted_label, "predicted_class_id": predicted_class_id}

    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing or invalid input key: {e}. Please ensure all required fields are provided and correctly named.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Data type error or invalid value: {e}. Please ensure correct data types for all fields and valid categorical values.")
    except Exception as e:
        print(f"An unexpected error occurred during prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}. Please check server logs.")