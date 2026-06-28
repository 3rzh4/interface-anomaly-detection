import os
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, send_file, redirect, url_for
from werkzeug.utils import secure_filename
from sklearn.preprocessing import MinMaxScaler
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0 = semua log, 1 = hanya error + warning, 2 = hanya error

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

app = Flask(__name__, static_folder='static')
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def build_autoencoder(input_dim):
    inp = Input(shape=(input_dim,))
    enc = Dense(8, activation='relu')(inp)
    enc = Dense(4, activation='relu')(enc)
    dec = Dense(8, activation='relu')(enc)
    dec = Dense(input_dim, activation='sigmoid')(dec)
    model = Model(inp, dec)
    model.compile(optimizer=Adam(0.01), loss='mse')
    return model

# ... (bagian atas tetap sama)
@app.route('/', methods=['GET', 'POST'])
def index():
    summary = {}
    diagnosis = ""
    kualitas_tanah = ""
    table = None
    download_name = None
    jumlah_data = 0
    jumlah_anomali = 0
    jumlah_normal = 0
    re_avg = None

    if request.method == 'POST':
        f = request.files['file']
        if not f or f.filename == '':
            return redirect(request.url)

        fn = secure_filename(f.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], fn)
        f.save(path)

        df = pd.read_csv(path, encoding='latin-1', on_bad_lines='skip')
        df.columns = df.columns.str.strip()
        cols = ['pH Tanah', 'Kelembapan Tanah', 'Suhu Udara', 'Kelembapan Udara']
        df = df[cols].apply(pd.to_numeric, errors='coerce').dropna()

        # Cek apakah data kosong
        if df.empty:
            return render_template('index.html',
            error_message="File tidak memiliki data valid setelah diproses. Pastikan semua kolom terisi dengan benar.")


        avg = df.mean()
        summary = avg.round(2).to_dict()
        jumlah_data = len(df)

        opt = {
            'pH Tanah': (4.5,7), 'Kelembapan Tanah': (40,60),
            'Suhu Udara': (16,33), 'Kelembapan Udara': (40,80)
        }
        diag = []
        kondisi_terpenuhi = 0
        sangat_buruk = False

        # Ambang ekstrem untuk deteksi kondisi sangat buruk
        ambang_extreme = {
            'pH Tanah': (4.5, 8.5),
            'Kelembapan Tanah': (10, 90),
            'Suhu Udara': (10, 45),
            'Kelembapan Udara': (20, 90)
        }

        for k, v in summary.items():
            if v < ambang_extreme[k][0] or v > ambang_extreme[k][1]:
                sangat_buruk = True
                diag.append(f"{k} sangat tidak normal")
            elif v < opt[k][0]:
                diag.append(f"{k} kurang")
            elif v > opt[k][1]:
                diag.append(f"{k} berlebih")
            else:
                diag.append(f"{k} ideal")
                kondisi_terpenuhi += 1
        diagnosis = ", ".join(diag)

        if sangat_buruk:
            kualitas_tanah = "Sangat Buruk"
        elif kondisi_terpenuhi == 4:
            kualitas_tanah = "Bagus"
        elif kondisi_terpenuhi >= 2:
            kualitas_tanah = "Cukup Bagus"
        else:
            kualitas_tanah = "Kurang Bagus"


        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(df)
        ae = build_autoencoder(scaled.shape[1])
        ae.fit(scaled, scaled, epochs=30, batch_size=16, verbose=0)

        pred = ae.predict(scaled)
        err = np.mean((scaled - pred)**2, axis=1)
        re_avg = round(err.mean(), 4)
        thr = np.percentile(err, 95)
        anom = err > thr
        jumlah_anomali = int(anom.sum())
        jumlah_normal = int(jumlah_data - jumlah_anomali)

        out = df.copy()
        out['Reconstruction Error'] = err.round(4)
        out['Anomaly'] = anom
        download_name = 'hasil_diagnosis.csv'
        out.to_csv(os.path.join(app.config['UPLOAD_FOLDER'], download_name), index=False)
        table = out.to_dict(orient='records')
        columns = list(out.columns)
    else:
        columns = []

    return render_template('index.html',
                           re_avg=re_avg,
                           summary=summary,
                           diagnosis=diagnosis,
                           kualitas_tanah=kualitas_tanah,
                           table=table,
                           columns=columns,
                           download_name=download_name,
                           jumlah_data=jumlah_data,
                           jumlah_anomali=jumlah_anomali,
                           jumlah_normal=jumlah_normal,
                           error_message=None)

@app.route('/download/<filename>')
def download(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename), as_attachment=True)

@app.route('/reset')
def reset():
    return redirect(url_for('index'))

if __name__ == '__main__':
    try:
        app.run(debug=True)
    except Exception as e:
        print(f"Terjadi error saat menjalankan server: {e}")
