# BliMart Analytics & Smart Shopping App

Aplikasi interaktif **Data Mining dan Visualisasi** menggunakan **Groceries Dataset** (`Member_number`, `Date`, `itemDescription`) dengan desain bersih biru–putih bergaya Blibli:
- **Sidebar Kiri**: Menu navigasi analitik (*Ringkasan & KPI*, *Segmentasi Pelanggan*, *Pola Keranjang*, *Evaluasi Model*, *Data & Unduh File*) serta pemilih akun pelanggan.
- **Panel Tengah**: Dashboard analitik statistik (EDA, RFM + K-Means Clustering, FP-Growth vs. Apriori Association Rules, dan Evaluasi Hybrid Collaborative Filtering).
- **Panel Kanan**: Simulasi aplikasi belanja online **BliMart** dalam bingkai smartphone — murni tampilan e-commerce konsumen tanpa istilah statistik (*Beli Lagi*, *Rekomendasi Untukmu*, *Pencarian Pintar*, *Paket Belanja Populer*, *Troli*, dan *Akun*) yang tersinkronisasi secara real-time dengan dashboard analitik.

## Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Publish ke GitHub & Streamlit Community Cloud
1. Unduh paket siap deploy (`BliMart_Streamlit_Deploy.zip`) dari menu **📦 Data & Unduh File** di dashboard atau dari folder `output/`.
2. Ekstrak folder `BliMart_Streamlit_App` lalu unggah seluruh isinya ke repository GitHub publik Anda.
3. Buka https://share.streamlit.io, masuk dengan GitHub, klik **Create app → Yup, I have an app**, pilih repository tersebut dengan Main file path `app.py`, lalu klik **Deploy!**.
