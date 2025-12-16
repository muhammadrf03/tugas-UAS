import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =============================
# PAGE CONFIG
# =============================
st.set_page_config(
    page_title="Sistem Rekomendasi Skincare",
    page_icon="💆‍♀️",
    layout="centered",
)

# =============================
# LOAD DATASET
# =============================
df = pd.read_csv("skincare_dataset.csv")
features = ["oiliness", "dryness", "sensitivity", "acne", "texture_issue"]

# Normalisasi
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

# =============================
# HEADER
# =============================
st.markdown("""
    <h1 style='text-align:center; color:#ff77b4;'>💆‍♀️ SkinCare Recommendation System</h1>
    <p style='text-align:center; font-size:18px;'>
        Dapatkan rekomendasi skincare terbaik berdasarkan kondisi kulitmu 💗
    </p>
""", unsafe_allow_html=True)

st.write("### Masukkan kondisi kulit kamu:")

# =============================
# INPUT UI
# =============================
col1, col2 = st.columns(2)

with col1:
    oiliness = st.slider("Tingkat Minyak", 0, 10, 5)
    dryness = st.slider("Tingkat Kekeringan", 0, 10, 5)
    sensitivity = st.slider("Sensitivitas Kulit", 0, 10, 5)

with col2:
    acne = st.slider("Masalah Jerawat", 0, 10, 5)
    texture_issue = st.slider("Masalah Tekstur Kulit", 0, 10, 5)

# =============================
# PROCESS
# =============================
user_data = pd.DataFrame([[oiliness, dryness, sensitivity, acne, texture_issue]],
                         columns=features)

user_scaled = scaler.transform(user_data)
user_cluster = kmeans.predict(user_scaled)[0]

# =============================
# RESULT DISPLAY
# =============================
st.markdown("---")
st.subheader("📌 Hasil Analisis Kulit")

# Card hasil cluster (versi diperbaiki)
st.markdown(f"""
<div style='
    background-color:#ffd6e8; 
    padding:25px; 
    border-radius:15px; 
    border: 1px solid #ff8abb;
'>
    <h3 style='
        text-align:center; 
        color:#b3005f;
        font-weight:700;
    '>
        ✨ Kamu termasuk dalam Cluster <b>{user_cluster}</b> ✨
    </h3>
</div>
""", unsafe_allow_html=True)

# Ambil rekomendasi
cluster_data = df[df["cluster"] == user_cluster]
recommendation = cluster_data.sample(1).iloc[0]["recommendation"]

st.subheader("💖 Rekomendasi Skincare Untukmu Yang Mengandung :")
st.success(recommendation)

# Extra
with st.expander("📊 Lihat Dataset & Cluster"):
    st.dataframe(df)
