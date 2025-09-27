# streamlit_app.py
import streamlit as st
import requests
import json

# URL endpoint FastAPI Anda
# Pastikan ini sesuai dengan alamat di mana FastAPI Anda berjalan
FASTAPI_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Obesity Prediction App", layout="centered")

st.title(" Obesity Prediction ⚖️")
st.markdown("""
Aplikasi ini memprediksi tingkat obesitas berdasarkan data input.
Masukkan informasi di bawah untuk mendapatkan prediksi.
""")

# --- Formulir Input ---
st.header("Input Data Pasien")

with st.form("obesity_prediction_form"):
    # Grouping inputs for better readability
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age (years)", min_value=1, max_value=100, value=25)
        height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0, format="%.1f")
        weight = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=70.0, format="%.1f")
        family_history_with_overweight = st.selectbox("Family history with overweight?", ["yes", "no"])
        favc = st.selectbox("Frequent consumption of high caloric food (FAVC)?", ["yes", "no"])
        fcvc = st.slider("Frequency of consumption of vegetables (FCVC)", min_value=1.0, max_value=3.0, value=2.0, step=0.1)
        ncp = st.slider("Number of main meals (NCP)", min_value=1.0, max_value=4.0, value=3.0, step=0.1)

    with col2:
        caec = st.selectbox("Consumption of food between meals (CAEC)", ["no", "Sometimes", "Frequently", "Always"])
        smoke = st.selectbox("Smoker?", ["yes", "no"])
        ch2o = st.slider("Consumption of water (CH2O)", min_value=1.0, max_value=3.0, value=2.0, step=0.1)
        scc = st.selectbox("Monitor calorie consumption (SCC)?", ["yes", "no"])
        faf = st.slider("Physical activity frequency (FAF)", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
        tue = st.slider("Time using technology devices (TUE)", min_value=0.0, max_value=2.0, value=1.0, step=0.1)
        calc = st.selectbox("Consumption of alcohol (CALC)", ["no", "Sometimes", "Frequently", "Always"])
        mtrans = st.selectbox("Mode of transportation (MTRANS)", ["Public_Transportation", "Walking", "Automobile", "Bike", "Motorbike"])

    submitted = st.form_submit_button("Predict Obesity Level")

    if submitted:
        # Siapkan data dalam format yang diharapkan oleh FastAPI
        input_data = {
            "Gender": gender,
            "Age": age,
            "Height": height,
            "Weight": weight,
            "family_history_with_overweight": family_history_with_overweight,
            "FAVC": favc,
            "FCVC": fcvc,
            "NCP": ncp,
            "CAEC": caec,
            "SMOKE": smoke,
            "CH2O": ch2o,
            "SCC": scc,
            "FAF": faf,
            "TUE": tue,
            "CALC": calc,
            "MTRANS": mtrans
        }

        st.json(input_data) # Untuk debug: Menampilkan JSON yang dikirim

        try:
            # Kirim data ke API FastAPI
            response = requests.post(FASTAPI_URL, json=input_data)
            response.raise_for_status() # Akan memunculkan HTTPError untuk status kode 4xx/5xx

            prediction_result = response.json()

            st.subheader("Hasil Prediksi")
            if "prediction" in prediction_result:
                st.success(f"Tingkat Obesitas yang Diprediksi: **{prediction_result['prediction']}**")
                if "predicted_class_id" in prediction_result:
                    st.info(f"ID Kelas Prediksi: {prediction_result['predicted_class_id']}")
            else:
                st.error("Format respons API tidak valid. 'prediction' tidak ditemukan.")
                st.write(prediction_result) # Menampilkan respons mentah untuk debugging

        except requests.exceptions.ConnectionError:
            st.error("Tidak dapat terhubung ke Backend API. Pastikan FastAPI backend sedang berjalan di http://127.0.0.1:8000.")
        except requests.exceptions.HTTPError as e:
            st.error(f"Error dari Backend API: {e}")
            st.error(f"Detail: {response.json().get('detail', 'No detail provided.')}")
        except json.JSONDecodeError:
            st.error("Gagal mendekode respons JSON dari API. Respons API mungkin tidak valid.")
        except Exception as e:
            st.error(f"Terjadi kesalahan tak terduga: {e}")

st.markdown("""
---
*Pastikan backend FastAPI Anda berjalan di `http://127.0.0.1:8000` sebelum menjalankan aplikasi Streamlit ini.*
""")