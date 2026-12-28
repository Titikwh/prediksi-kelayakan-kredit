# =====================================================================
# APLIKASI STREAMLIT: PREDIKSI DENGAN MODEL MACHINE LEARNING
# File ini membaca model_terbaik.joblib (hasil Bagian 11 di notebook)
# lalu membuat formulir input dan menampilkan hasil prediksinya.
# Letakkan app.py, model_terbaik.joblib, dan requirements.txt di folder yang sama.
# =====================================================================
import joblib
import numpy as np
import pandas as pd
import streamlit as st

NAMA_FILE_MODEL = "model_terbaik.joblib"          # harus sama dengan nama file hasil simpan di notebook

st.set_page_config(page_title="Prediksi Machine Learning", layout="centered")


# ---------------------------------------------------------------------
# 1. Muat model (hanya sekali, lalu disimpan di memori supaya cepat)
# ---------------------------------------------------------------------
@st.cache_resource
def muat_paket():
    return joblib.load(NAMA_FILE_MODEL)

try:
    paket = muat_paket()
except Exception as e:
    st.error("Model tidak bisa dimuat. Pastikan file model_terbaik.joblib ada di repository "
             "dan versi scikit-learn di requirements.txt sama dengan versi di notebook.")
    st.code(str(e))
    st.stop()


# ---------------------------------------------------------------------
# 2. Fungsi prediksi (sama dengan di notebook, hanya print diganti st.warning)
# ---------------------------------------------------------------------
def prediksi_data_baru(baru, paket):
    """Mengolah data baru seperti data latih, lalu memprediksinya. 'baru' berupa tabel (DataFrame)."""
    kurang = [k for k in paket["kolom_masuk"] if k not in baru.columns]
    if kurang:
        raise ValueError(f"Kolom berikut belum ada di data baru: {kurang}")
    b = baru[paket["kolom_masuk"]].copy()

    # 1. Rapikan: kolom angka dipastikan angka, kolom teks dibuang spasi berlebihnya
    for k in paket["kolom_angka"]:
        b[k] = pd.to_numeric(b[k], errors="coerce")
    for k in paket["kolom_kategori"]:
        b[k] = b[k].where(b[k].isna(), b[k].astype(str).str.strip())
        asing = set(b[k].dropna()) - set(paket["kategori_dikenal"][k])
        if asing:
            st.warning(f"Kolom '{k}' berisi nilai yang belum dikenal model: {sorted(asing)}")

    # 2. Nilai tidak wajar dijadikan kosong
    for kolom, (batas_min, batas_maks) in paket["aturan_wajar"].items():
        if kolom in b.columns:
            if batas_min is not None:
                b.loc[b[kolom] < batas_min, kolom] = np.nan
            if batas_maks is not None:
                b.loc[b[kolom] > batas_maks, kolom] = np.nan

    # 3. Isi data kosong dengan nilai dari data latih
    for k, nilai in {**paket["isi_angka"], **paket["isi_kategori"]}.items():
        b[k] = b[k].fillna(nilai)

    # 4. Feature engineering (rumus yang sama)
    for nama_baru, rumus in paket["fitur_baru"].items():
        nilai = b.eval(rumus).replace([np.inf, -np.inf], np.nan)
        b[nama_baru] = nilai.fillna(paket["isi_fitur_baru"][nama_baru])

    # 5. Outlier: nilai ekstrem dipotong dengan batas dari data latih
    for k, (bawah, atas) in paket["batas_klip"].items():
        b[k] = b[k].clip(bawah, atas)

    # 6. Encoding, lalu samakan susunan kolom dengan data latih
    b = pd.get_dummies(b, columns=paket["kolom_kategori"], dtype=int)
    b = b.reindex(columns=paket["kolom_encoding"], fill_value=0)

    # 7. Scaling dengan skala dari data latih
    if paket["penskala"] is not None:
        b[paket["kolom_skala"]] = paket["penskala"].transform(b[paket["kolom_skala"]])

    # 8. Pengurangan fitur
    if paket["pca"] is not None:
        b = pd.DataFrame(paket["pca"].transform(b), index=b.index, columns=paket["kolom_akhir"])
    else:
        b = b[paket["kolom_akhir"]]

    # 9. Prediksi
    model = paket["model"]
    hasil = pd.DataFrame(index=baru.index)
    if paket["jenis_tugas"] == "klasifikasi":
        hasil["Prediksi"] = [paket["nama_kelas"][int(i)] for i in model.predict(b)]
        if hasattr(model, "predict_proba"):
            peluang = model.predict_proba(b)
            for j, kode in enumerate(model.classes_):
                hasil[f"Peluang {paket['nama_kelas'][int(kode)]}"] = peluang[:, j].round(3)
    elif paket["jenis_tugas"] == "regresi":
        hasil["Prediksi"] = model.predict(b).round(3)
    else:
        hasil["Klaster"] = model.predict(b)
    return hasil


def judul_kolom(nama):
    """Mengubah 'pendapatan_juta' menjadi 'Pendapatan juta' agar enak dibaca."""
    return nama.replace("_", " ").capitalize()


def tampilkan_hasil(hasil):
    """Menampilkan hasil prediksi satu baris dengan tampilan yang mudah dibaca."""
    baris = hasil.iloc[0]
    jenis = paket["jenis_tugas"]
    if jenis == "klasifikasi":
        st.success(f"Hasil prediksi: **{baris['Prediksi']}**")
        kolom_peluang = [k for k in hasil.columns if k.startswith("Peluang ")]
        if kolom_peluang:
            st.caption("Peluang tiap kelas")
            tabel = pd.DataFrame({"Peluang": [float(baris[k]) for k in kolom_peluang]},
                                 index=[k.replace("Peluang ", "") for k in kolom_peluang])
            st.bar_chart(tabel)
    elif jenis == "regresi":
        st.metric("Hasil prediksi", f"{baris['Prediksi']:,.2f}")
    else:
        st.success(f"Data ini masuk ke klaster nomor **{int(baris['Klaster'])}**")


# ---------------------------------------------------------------------
# 3. Tampilan aplikasi
# ---------------------------------------------------------------------
st.title("Prediksi dengan Machine Learning")
st.write(f"Model yang dipakai: **{paket['nama_model']}**")

with st.sidebar:
    st.header("Tentang model")
    st.write(f"Jenis tugas: **{paket['jenis_tugas']}**")
    st.write("Data yang dibutuhkan:")
    for k in paket["kolom_masuk"]:
        st.write(f"- {k}")

tab_satu, tab_csv = st.tabs(["Isi satu data", "Unggah file CSV"])

# --- Tab 1: formulir untuk satu data ---
with tab_satu:
    with st.form("formulir"):
        isian = {}
        for k in paket["kolom_masuk"]:
            if k in paket["kolom_kategori"]:
                isian[k] = st.selectbox(judul_kolom(k), paket["kategori_dikenal"][k])
            else:
                nilai_awal = float(paket["isi_angka"][k])              # nilai awal = nilai tengah (median) data latih
                langkah = 1.0 if nilai_awal.is_integer() else None     # kolom bulat naik-turun 1 per klik
                isian[k] = st.number_input(judul_kolom(k), value=nilai_awal, step=langkah, format="%g")
        kirim = st.form_submit_button("Prediksi")
    if kirim:
        try:
            tampilkan_hasil(prediksi_data_baru(pd.DataFrame([isian]), paket))
        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

# --- Tab 2: banyak data sekaligus lewat file CSV ---
with tab_csv:
    st.write("Unggah file CSV yang kolomnya sama dengan data asli (kolom target tidak wajib ada).")
    berkas = st.file_uploader("Pilih file CSV", type="csv")
    if berkas is not None:
        try:
            data_csv = pd.read_csv(berkas)
            hasil_csv = prediksi_data_baru(data_csv, paket)
            gabungan = pd.concat([data_csv, hasil_csv], axis=1)
            st.dataframe(gabungan)
            st.download_button("Unduh hasil (CSV)", gabungan.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")
