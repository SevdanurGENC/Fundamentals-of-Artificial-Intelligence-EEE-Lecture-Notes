import numpy as np, pandas as pd
rng = np.random.default_rng(7); N = 2400; P_STC = 100.0          # 100 kWp'lik bir PV dizisi
saat = rng.integers(6, 19, N); gun = rng.integers(1, 366, N)
mevsim = 0.75 + 0.25*np.cos(2*np.pi*(gun - 200)/365)              # yaz 1.0, kış 0.5
gunes = np.clip(np.sin(np.pi*(saat - 5.5)/13.5), 0, None)        # günlük yay
bulut = rng.beta(2, 5, N)                                          # 0 açık … 1 kapalı
isinim = np.clip(1000*mevsim*gunes*(1 - 0.85*bulut) + rng.normal(0, 25, N), 0, None)
ortam = 8 + 22*mevsim*gunes + rng.normal(0, 3, N) + 6*(1 - bulut)
ruzgar = np.clip(rng.gamma(2, 1.5, N), 0, None)
modul = ortam + (isinim/1000)*(30 - 1.6*ruzgar) + rng.normal(0, 1.5, N)   # NOCT yaklaşımı
nem = np.clip(45 + 35*bulut + rng.normal(0, 8, N), 10, 100)
durum = rng.choice(["normal", "kirli", "golge", "ariza"], N, p=[.55, .2, .15, .1])
etki = np.where(durum == "normal", 1.0, np.where(durum == "kirli", rng.uniform(0.80, 0.92, N), np.where(durum == "golge", rng.uniform(0.45, 0.75, N), rng.uniform(0.15, 0.40, N))))
etki = np.where((durum == "golge") & (gunes < 0.35), rng.uniform(0.9, 1.0, N), etki)       # gölge: güneş alçakken belirsiz
guc = P_STC*(isinim/1000)*(1 - 0.004*(modul - 25))*etki + rng.normal(0, 1.2, N); guc = np.clip(guc, 0, None)
gerilim = 600*(1 - 0.0035*(modul - 25))*np.where(durum == "ariza", rng.uniform(0.6, 0.85, N), 1) + rng.normal(0, 4, N)
akim = np.where(gerilim > 1, guc*1000/gerilim, 0)
df = pd.DataFrame({"saat": saat, "gun": gun, "isinim_Wm2": isinim.round(0), "ortam_sicaklik_C": ortam.round(1), "modul_sicaklik_C": modul.round(1),
                   "ruzgar_ms": ruzgar.round(1), "nem_pct": nem.round(0), "gerilim_V": gerilim.round(1), "akim_A": akim.round(2), "guc_kW": guc.round(2), "durum": durum})
df.to_csv("pv_dizi.csv", index=False); import os; print(df.shape, df.durum.value_counts().to_dict(), round(os.path.getsize("pv_dizi.csv")/1e3), "KB")
