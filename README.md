# Underwater Vessel Noise — paket submit PIN MEDIA (@pinmedia)

- `WRITEUP.pdf` — write-up final siap unggah (form write-up di halaman challenge, maks 10 MB/file).
- `WRITEUP.md` — versi teks yang sama.
- `model.py` — model utama (simulation-trained ridge). Jalankan dengan Test.csv asli:
  `python3 model.py --test Test.csv --sample SampleSubmission.csv --out submission.csv`
- `baseline.py` — estimator excess-energy yang ditolak (pembanding, dijelaskan di write-up).
- `make_figures.py`, `fig1..3*.png`, `metrics.json` — figur & angka validasi sintetis.
- `code_package.zip` — semua kode+figur untuk unggah sebagai file kode (maks 10 MB).

Semua angka validasi adalah SINTETIS (data asli butuh login Zindi); bukan estimasi leaderboard.
Tidak ada data eksternal yang dipakai. Test.csv hanya untuk inferensi.
