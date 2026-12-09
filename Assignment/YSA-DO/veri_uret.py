import numpy as np, pandas as pd
rng = np.random.default_rng(42); fs, N = 500, 256; t = np.arange(N)/fs
SINIF = ["normal", "kirik_rotor", "rulman", "eksantriklik"]
rows = []
for k, ad in enumerate(SINIF):
    for i in range(300):
        A = rng.uniform(0.8, 1.2); faz = rng.uniform(0, 2*np.pi); yuk = rng.uniform(40, 100)   # yük %
        x = A*np.sin(2*np.pi*50*t + faz) + 0.04*A*np.sin(2*np.pi*150*t + 3*faz) + 0.02*A*np.sin(2*np.pi*250*t)
        if ad == "kirik_rotor":            # kayma frekansında yan bantlar: 50 ± 2·s·50 (s ≈ 0.03–0.06)
            s = rng.uniform(0.03, 0.06); m = rng.uniform(0.08, 0.18)
            x += m*A*np.sin(2*np.pi*(50 - 2*s*50)*t + faz) + m*A*np.sin(2*np.pi*(50 + 2*s*50)*t + faz)
        elif ad == "rulman":               # periyodik darbeler (dış bilezik ≈ 100–130 Hz) + sönümlü rezonans
            fb = rng.uniform(100, 130); imp = np.zeros(N); n0 = int(rng.uniform(0, fs/fb))
            for n in np.arange(n0, N, fs/fb): 
                n = int(n); L = min(N - n, 12); imp[n:n+L] += np.exp(-np.arange(L)/3)*np.sin(2*np.pi*180*np.arange(L)/fs)
            x += rng.uniform(0.12, 0.25)*A*imp
        elif ad == "eksantriklik":          # rotor frekansında yan bantlar: 50 ± fr (fr ≈ 23–25 Hz)
            fr = rng.uniform(23, 25); m = rng.uniform(0.06, 0.15)
            x += m*A*np.sin(2*np.pi*(50 - fr)*t) + m*A*np.sin(2*np.pi*(50 + fr)*t)
        x += rng.normal(0, 0.05, N)
        rms = np.sqrt(np.mean(x**2)); tepe = np.max(np.abs(x)); kurt = np.mean((x - x.mean())**4)/np.var(x)**2
        X = np.abs(np.fft.rfft(x*np.hanning(N))); f = np.fft.rfftfreq(N, 1/fs)
        yanbant = (X[(f > 20) & (f < 46)].sum() + X[(f > 54) & (f < 80)].sum())/X[(f >= 48) & (f <= 52)].sum()   # 50 Hz etrafındaki yan bant enerjisi
        rows.append([round(yuk, 1), round(rms, 4), round(tepe, 4), round(kurt, 3), round(yanbant, 4)] + list(x.round(3)) + [ad])
cols = ["yuk_pct", "rms", "tepe", "kurtosis", "yanbant_orani"] + [f"s{i}" for i in range(N)] + ["sinif"]
df = pd.DataFrame(rows, columns=cols).sample(frac=1, random_state=0).reset_index(drop=True)
df.to_csv("motor_akim.csv", index=False); print(df.shape, df.sinif.value_counts().to_dict()); import os; print(os.path.getsize("motor_akim.csv")/1e6, "MB")
