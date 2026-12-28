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

# Tampilan popup untuk hasil klasifikasi. Kunci = nama kelas (huruf kecil). Boleh diubah sesuai kebutuhan.
PESAN_KELAS = {
    "layak": {"judul": "Nasabah LAYAK Mendapat Kredit", "ikon": "✅", "warna": ("#0F9D58", "#3DDC84"),
              "kiri": "Nilai plus nasabah", "kanan": "Perlu diperhatikan", "sebab": "Faktor yang paling mendukung"},
    "tidak layak": {"judul": "Nasabah TIDAK LAYAK Mendapat Kredit", "ikon": "⛔", "warna": ("#C62828", "#FF7A59"),
                    "kiri": "Penyebab utama", "kanan": "Nilai plus nasabah", "sebab": "Penyebab utama"},
}
PESAN_UMUM = {"judul": "Hasil prediksi: {kelas}", "ikon": "📊", "warna": ("#2F6FDE", "#6FA3FF"),
              "kiri": "Faktor yang mendukung hasil", "kanan": "Faktor yang berlawanan dengan hasil",
              "sebab": "Faktor yang paling mendukung"}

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
# 2. Fungsi prediksi (sama dengan di notebook, hanya print diganti st.warning;
#    langkah 1-8 dipisah menjadi siapkan_fitur supaya bisa dipakai juga untuk penjelasan hasil)
# ---------------------------------------------------------------------
def siapkan_fitur(baru, paket):
    """Langkah 1-8: mengolah data baru seperti data latih, sampai siap dimasukkan ke model."""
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

    return b


def prediksi_data_baru(baru, paket):
    """Mengolah data baru seperti data latih (langkah 1-8), lalu memprediksinya (langkah 9)."""
    b = siapkan_fitur(baru, paket)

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
# 2b. Penjelasan hasil: data mana yang paling menjelaskan hasilnya
# Caranya: nilai yang diisi dibandingkan dengan contoh data latih (disimpan di file model sebagai "profil").
# Kalau nilai itu jauh lebih sering muncul pada satu kelas, nilai itu menjadi alasan untuk kelas tersebut.
# ---------------------------------------------------------------------
def angka_rapi(v):
    return f"{float(v):.2f}".rstrip("0").rstrip(".")


def persen(x):
    return "kurang dari 1%" if x < 0.01 else f"{x:.0%}"


def hitung_faktor(isian, kelas):
    """Daftar (kolom, bukti, persen di kelas hasil, persen di kelas lain), dari bukti terkuat.
    Bukti positif = nilai itu lebih umum pada kelas hasil. Bukti negatif = lebih umum pada kelas lain."""
    profil = paket.get("profil")
    if profil is None:
        return None                                    # file model lama: belum ada profil
    ya = (profil["kelas"] == kelas).values
    n_ya, n_lain = int(ya.sum()), int((~ya).sum())
    if n_ya == 0 or n_lain == 0:
        return None
    hasil = []
    for k in paket["kolom_masuk"]:
        kolom = profil[k]
        if k in paket["kolom_kategori"]:
            cocok = (kolom.astype(str) == str(isian[k])).values
            n_kelompok = max(kolom.nunique(), 1)
        else:
            tepi = np.unique(np.quantile(kolom.dropna(), [0, .2, .4, .6, .8, 1]))
            if len(tepi) < 2:
                continue
            n_kelompok = len(tepi) - 1
            nomor = lambda x: np.clip(np.digitize(x, tepi[1:-1]), 0, n_kelompok - 1)
            cocok = (nomor(kolom.values.astype(float)) == nomor(float(isian[k]))) & kolom.notna().values
        a, b = int(cocok[ya].sum()), int(cocok[~ya].sum())
        bukti = float(np.log(((a + 1) / (n_ya + n_kelompok)) / ((b + 1) / (n_lain + n_kelompok))))
        hasil.append((k, bukti, a / n_ya, b / n_lain))
    return sorted(hasil, key=lambda t: -abs(t[1]))


def nama_lain(kelas):
    lain = [x for x in (paket["nama_kelas"] or []) if x != kelas]
    return lain[0].lower() if len(lain) == 1 else "kelas lain"


def nilai_teks(k, isian):
    return str(isian[k]) if k in paket["kolom_kategori"] else angka_rapi(isian[k])


def singkat(k, isian):
    """Contoh: 'rasio cicilan 0.9'."""
    return f"{judul_kolom(k).lower()} {nilai_teks(k, isian)}"


def rincian(k, isian, kelas, p_ya, p_lain):
    """Contoh: 'riwayat telat 0 (nilai sekitar ini ada pada 31% data layak dan kurang dari 1% data tidak layak)'."""
    return (f"{singkat(k, isian)} (nilai sekitar ini ada pada {persen(p_ya)} data {kelas.lower()} "
            f"dan {persen(p_lain)} data {nama_lain(kelas)})")


def kekuatan(d):
    a = abs(d)
    return "kuat" if a >= 1.0 else "sedang" if a >= 0.6 else "ringan"


@st.dialog("Hasil Penilaian", width="large")
def popup_hasil(isian, hasil):
    baris = hasil.iloc[0]
    kelas = str(baris["Prediksi"])
    pesan = PESAN_KELAS.get(kelas.lower(), PESAN_UMUM)
    w1, w2 = pesan["warna"]
    peluang = float(baris[f"Peluang {kelas}"]) if f"Peluang {kelas}" in hasil.columns else None

    # Kotak hasil utama
    st.markdown(
        f"""<div style="background:linear-gradient(135deg,{w1},{w2});padding:26px 20px;border-radius:18px;
        text-align:center;color:white;box-shadow:0 6px 18px rgba(0,0,0,.18)">
        <div style="font-size:58px;line-height:1.1">{pesan['ikon']}</div>
        <div style="font-size:26px;font-weight:800;margin-top:6px">{pesan['judul'].format(kelas=kelas)}</div>
        </div>""", unsafe_allow_html=True)
    if peluang is not None:
        st.markdown(
            f"""<div style="margin:16px 0 6px;font-size:15px">Keyakinan model: <b>{peluang:.0%}</b></div>
            <div style="background:rgba(128,128,128,.25);border-radius:10px;height:14px;overflow:hidden">
            <div style="width:{peluang * 100:.0f}%;height:100%;background:linear-gradient(90deg,{w1},{w2})"></div></div>""",
            unsafe_allow_html=True)

    # Ringkasan alasan
    faktor = hitung_faktor(isian, kelas)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.markdown("#### Ringkasan")
    if faktor is None:
        st.write("Rincian alasan belum tersedia. Simpan ulang model memakai sel Bagian 11 versi terbaru di notebook, "
                 "lalu unggah file model_terbaik.joblib yang baru.")
        return
    mendukung = [f for f in faktor if f[1] >= 0.35]
    menahan = [f for f in faktor if f[1] <= -0.35]
    teks = f"Berdasarkan data yang diisi, nasabah diprediksi **{kelas}**."
    if mendukung:
        teks += f" {pesan['sebab']}: {'; '.join(singkat(f[0], isian) for f in mendukung[:2])}."
    if menahan:
        teks += f" Hal yang berlawanan dengan hasil ini: {singkat(menahan[0][0], isian)}."
    if not mendukung and not menahan:
        teks += " Tidak ada satu data pun yang menonjol, jadi hasilnya mengikuti kombinasi seluruh data."
    st.info(teks)

    # Rincian faktor
    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown(f"**{pesan['kiri']}**")
        if mendukung:
            for k, d, p1, p2 in mendukung[:4]:
                st.markdown(f"- :green[▲] {rincian(k, isian, kelas, p1, p2)} _(bukti {kekuatan(d)})_")
        else:
            st.caption("Tidak ada faktor yang menonjol.")
    with kanan:
        st.markdown(f"**{pesan['kanan']}**")
        if menahan:
            for k, d, p1, p2 in menahan[:4]:
                st.markdown(f"- :red[▼] {rincian(k, isian, kelas, p1, p2)} _(bukti {kekuatan(d)})_")
        else:
            st.caption("Tidak ada faktor yang menonjol.")

    with st.expander("Data yang dinilai"):
        st.table(pd.DataFrame({"Nilai": [str(isian[k]) if k in paket["kolom_kategori"] else angka_rapi(isian[k]) for k in paket["kolom_masuk"]]},
                              index=[judul_kolom(k) for k in paket["kolom_masuk"]]))
    st.caption("Alasan dihitung dengan membandingkan data yang diisi dengan pola di data latih. Model memutuskan dari gabungan seluruh data, jadi ini perkiraan. "
               "Keputusan akhir tetap perlu pertimbangan petugas.")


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
            hasil_satu = prediksi_data_baru(pd.DataFrame([isian]), paket)
            if paket["jenis_tugas"] == "klasifikasi":
                popup_hasil(isian, hasil_satu)          # klasifikasi: hasil muncul sebagai popup
            else:
                tampilkan_hasil(hasil_satu)             # regresi dan clustering: tampil di halaman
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
