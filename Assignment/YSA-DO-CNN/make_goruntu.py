# -*- coding: utf-8 -*-
"""Görüntü uygulaması (çevrimdışı): ELPV güneş hücresi EL görüntüleri 48×48 → npz (~4.6 MB) + öğrenci/cevaplı defterler."""
import numpy as np, torch, torch.nn.functional as F, os, nbformat as nbf
from elpv_dataset.utils import load_dataset
im, p, tip = load_dataset()
x = torch.tensor(im, dtype=torch.float32)[:, None]
X48 = F.interpolate(x, size=(48, 48), mode="area").round().clamp(0, 255).to(torch.uint8)[:, 0].numpy()
np.savez_compressed("gunes_hucresi_48.npz", X=X48, y=(p >= 0.5).astype(np.int64), olasilik=p.astype(np.float32), tip=np.array(tip).astype("U4"))
print("gunes_hucresi_48.npz:", X48.shape, round(os.path.getsize("gunes_hucresi_48.npz")/1e6, 2), "MB")

H = []
md = lambda s: H.append(("md", s.strip())); kod = lambda s: H.append(("kod", s.strip())); gorev = lambda o, c: H.append(("gorev", (o.strip(), c.strip())))

md("""
# Uygulama 2: Güneş Hücresi Görüntülerinde Çatlak Tespiti — Görüntülerle Derin Öğrenme

**Yapay Zekâ Temelleri · EEM** · Bu kez girdi bir **görüntü**: fotovoltaik modüllerin elektrolüminesans (EL) kamerasıyla çekilmiş hücre görüntüleri. Çatlak, kırık parmak ve ölü bölgeler EL görüntüsünde **koyu** görünür; bunlar panelde güç kaybı ve sıcak nokta demektir. Üretim hattında EL kamera + model ile kusurlu hücreyi ayıklamak gerçek bir endüstri uygulamasıdır.

**Veri: `gunes_hucresi_48.npz` (4.6 MB, internet gerekmez).** Gerçek ELPV veri setinin (2 624 hücre; Deitsch ve ark., *Solar Energy* 2019, CC BY-NC-SA 4.0) 48×48 piksele küçültülmüş hâli. Her hücre için: görüntü (gri, 0–255), etiket (0 = sağlam, 1 = kusurlu), uzmanın verdiği kusur olasılığı (0 / ⅓ / ⅔ / 1) ve hücre tipi (mono / poly).

### Nasıl çalışacağız?
- Hücreleri sırayla **Shift+Enter** ile çalıştırın; **GÖREV** hücrelerinde `____` boşluklarını doldurun. Her görevin üstünde ne istendiği ve minik bir örnek var.
- **KONTROL** satırları beklenen sonucu söyler. Sonuçları **Deney Defteri** tablolarına yazın.
- Bu veride sınıflar dengesiz (%31 kusurlu); bu yüzden doğruluk yerine **AUC** ve **kusurluların yakalanma oranı (recall)** raporlayacağız. Hazır `rapor(...)` fonksiyonu üçünü birden verir.

| Bölüm | Model | Girdi | Beklenen AUC |
|---|---|---|---|
| 1–2 | — | görüntülere bakış, hazırlık | — |
| 3 | **YSA-1:** scikit-learn MLP | 2 elle özellik (koyu oranı, en koyu bölge) | ≈ 0.77–0.80 |
| 4 | **YSA-2:** PyTorch MLP | 2 304 piksel | ≈ 0.82–0.85 (ezber!) |
| 5 | **DÖ-1:** 2-B CNN | 2 304 piksel | ≈ 0.85–0.87 |
| 6 | **DÖ-2:** CNN + veri artırma + eşik seçimi | — | ≈ 0.86–0.88 |
| 7 | Karşılaştırma, ağın baktığı yer | — | — |
""")
md("## 0. Kurulum ve veri yükleme\nColab'da: sol paneldeki **Dosyalar** → *Oturuma yükle* → `gunes_hucresi_48.npz`. Yerelde: defterle aynı klasör. Değiştirmeden çalıştırın.")
kod('''
import numpy as np, matplotlib.pyplot as plt, time, warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
torch.manual_seed(0); np.random.seed(0)

d = np.load("gunes_hucresi_48.npz")
G, y, olasilik, tip = d["X"], d["y"], d["olasilik"], d["tip"]      # G: (2624, 48, 48) uint8
SINIFLAR = ["sağlam", "kusurlu"]
print("görüntüler:", G.shape, "| kusurlu oranı: %.0f %%" % (100*y.mean()), "| tip:", dict(zip(*np.unique(tip, return_counts=True))))
''')
md("""
## 1. Görüntülere bakalım
**GÖREV 1.** Üst satıra 6 sağlam, alt satıra 6 kusurlu hücre çizin.

Minik örnek: `plt.imshow(G[i], cmap="gray")` i. görüntüyü gri çizer; `np.where(y == 1)[0][:6]` kusurlu ilk 6 indekstir.
""")
gorev('''
fig, axs = plt.subplots(2, 6, figsize=(12, 4.3))
for satir, s in enumerate((0, 1)):
    indeksler = np.where(y == ____)[0][:6]
    for ax, i in zip(axs[satir], indeksler):
        ax.imshow(G[i], cmap="____"); ax.set_title(f"{SINIFLAR[s]} · p={olasilik[i]:.2f} · {tip[i]}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.show()
# KONTROL: alt satırda koyu çizgiler (çatlak) ya da koyu bölgeler görünmeli. Bazı 'kusurlu' hücreler zor seçilir — uzman da 0.67 demiş.
''', '''
fig, axs = plt.subplots(2, 6, figsize=(12, 4.3))
for satir, s in enumerate((0, 1)):
    indeksler = np.where(y == s)[0][:6]
    for ax, i in zip(axs[satir], indeksler):
        ax.imshow(G[i], cmap="gray"); ax.set_title(f"{SINIFLAR[s]} · p={olasilik[i]:.2f} · {tip[i]}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.show()
# KONTROL: alt satırda koyu çizgiler (çatlak) ya da koyu bölgeler görünmeli. Bazı 'kusurlu' hücreler zor seçilir — uzman da 0.67 demiş.
''')
md("""
## 2. Hazırlık: böl, ölçekle, tensöre çevir
Üç parça: **eğitim** (öğrenmek), **doğrulama** (ayar yapmak, ezberi görmek), **test** (en sonda bir kez). Piksel değerlerini 0–255'ten 0–1'e, sonra eğitim ortalaması/std'si ile ölçekliyoruz.

**GÖREV 2.** Önce %20 test ayırın, kalanın %15'ini doğrulama yapın (ikisinde de `stratify` ile sınıf oranı korunsun).

Minik örnek: `a, b = train_test_split(indeksler, test_size=0.2, random_state=0, stratify=y[indeksler])`
""")
gorev('''
hepsi = np.arange(len(y))
i_kalan, i_test = train_test_split(hepsi, test_size=____, random_state=0, stratify=y[hepsi])
i_egit, i_dogr = train_test_split(i_kalan, test_size=____, random_state=0, stratify=y[____])
print("eğitim", len(i_egit), "| doğrulama", len(i_dogr), "| test", len(i_test))
# KONTROL: 1784 / 315 / 525
''', '''
hepsi = np.arange(len(y))
i_kalan, i_test = train_test_split(hepsi, test_size=0.2, random_state=0, stratify=y[hepsi])
i_egit, i_dogr = train_test_split(i_kalan, test_size=0.15, random_state=0, stratify=y[i_kalan])
print("eğitim", len(i_egit), "| doğrulama", len(i_dogr), "| test", len(i_test))
# KONTROL: 1784 / 315 / 525
''')
kod('''
# Değiştirmeden çalıştırın: tensörler ve raporlama fonksiyonu
X = torch.tensor(G, dtype=torch.float32)[:, None]/255.0                  # (N, 1, 48, 48), 0–1
mu, sd = X[i_egit].mean(), X[i_egit].std(); X = (X - mu)/sd              # eğitim istatistiğiyle ölçekle
yt = torch.tensor(y)
Xe, Xd, Xt = X[i_egit], X[i_dogr], X[i_test]; ye, yd, ytest = yt[i_egit], yt[i_dogr], yt[i_test]

def rapor(p, gercek, esik=0.5, ad=""):
    """p: kusur olasılıkları (0–1), gercek: 0/1. AUC, doğruluk ve kusurlu yakalama oranını yazdırır, AUC döndürür."""
    p, gercek = np.asarray(p), np.asarray(gercek); tahmin = (p > esik).astype(int)
    auc = roc_auc_score(gercek, p); dogruluk = (tahmin == gercek).mean(); recall = tahmin[gercek == 1].mean(); yanlis_alarm = tahmin[gercek == 0].mean()
    print(f"{ad:28s} AUC {auc:.3f} | doğruluk {dogruluk:.3f} | kusurluların %{100*recall:.0f}'i yakalandı | sağlamların %{100*yanlis_alarm:.0f}'i yanlış alarm (eşik {esik})")
    return auc
SONUC = {}
print("hazır:", tuple(Xe.shape), tuple(Xd.shape), tuple(Xt.shape))
''')
md("""
## 3. YSA-1: elle özellik + scikit-learn MLP
Görüntüye bakıp 'kusur koyu bir şeydir' dedik. O hâlde her hücreden iki sayı çıkaralım: **koyu piksel oranı** ve **en koyu %5 pikselin ortalaması**. Sonra 4. uygulamadaki gibi küçük bir YSA.

**GÖREV 3.** Özellikleri hesaplayan satırları tamamlayın; `MLPClassifier(hidden_layer_sizes=(16,))` eğitip test AUC'sini raporlayın.

Minik örnek: `(dizi < 0.4).mean(axis=(1, 2))` her görüntüde 0.4'ten koyu piksellerin oranı; `np.percentile(dizi.reshape(len(dizi), -1), 5, axis=1)` her görüntünün en koyu %5 sınırı. `model.predict_proba(X)[:, 1]` kusur olasılığıdır.
""")
gorev('''
ic = G[:, 6:42, 6:42]/255.0                                              # kenar çerçevesini at (her hücrede koyu)
koyu = (ic < ____).mean(axis=(1, 2))                                     # 0.45'ten koyu piksel oranı
enkoyu = np.percentile(ic.reshape(len(ic), -1), ____, axis=1)             # en koyu %5
Foz = np.stack([koyu, enkoyu], 1); olcek = StandardScaler().fit(Foz[i_egit])
ysa1 = MLPClassifier(hidden_layer_sizes=(____,), max_iter=1000, random_state=0).fit(olcek.transform(Foz[i_egit]), y[i_egit])
SONUC["YSA-1 (2 özellik)"] = rapor(ysa1.predict_proba(olcek.transform(Foz[i_test]))[:, 1], y[i_test], ad="YSA-1 (2 özellik)")
# KONTROL: AUC ≈ 0.77–0.80. İki sayı çatlağın şeklini/yerini taşımıyor — tavan burası.
''', '''
ic = G[:, 6:42, 6:42]/255.0                                              # kenar çerçevesini at (her hücrede koyu)
koyu = (ic < 0.45).mean(axis=(1, 2))                                     # 0.45'ten koyu piksel oranı
enkoyu = np.percentile(ic.reshape(len(ic), -1), 5, axis=1)                # en koyu %5
Foz = np.stack([koyu, enkoyu], 1); olcek = StandardScaler().fit(Foz[i_egit])
ysa1 = MLPClassifier(hidden_layer_sizes=(16,), max_iter=1000, random_state=0).fit(olcek.transform(Foz[i_egit]), y[i_egit])
SONUC["YSA-1 (2 özellik)"] = rapor(ysa1.predict_proba(olcek.transform(Foz[i_test]))[:, 1], y[i_test], ad="YSA-1 (2 özellik)")
# KONTROL: AUC ≈ 0.77–0.80. İki sayı çatlağın şeklini/yerini taşımıyor — tavan burası.
''')
md("""
## 4. YSA-2: tüm pikseller + PyTorch MLP
48×48 = 2 304 pikseli düz bir liste olarak ağa veriyoruz. Eğitim döngüsü hazır: `egit(model, epoch, lr, artir)` her epoch'ta **doğrulama AUC'sini** izler ve iki eğriyi çizer; `test_et(model, ad)` test sonucunu raporlar.
""")
kod('''
def olasilik_hesapla(model, Xk):
    model.eval()
    with torch.no_grad(): return torch.sigmoid(model(Xk).squeeze(1)).numpy()

def egit(model, epoch=20, lr=1e-3, bs=32, artir=None, ad="model", ciz=True):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4); kayip_e, auc_d = [], []; t0 = time.time()
    for ep in range(epoch):
        model.train(); perm = torch.randperm(len(Xe)); top = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i+bs]; xb = Xe[idx]
            if artir: xb = artir(xb)
            kayip = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), ye[idx].float())
            opt.zero_grad(); kayip.backward(); opt.step(); top += kayip.item()*len(idx)
        kayip_e.append(top/len(perm)); auc_d.append(roc_auc_score(yd, olasilik_hesapla(model, Xd)))
    if ciz:
        fig, axs = plt.subplots(1, 2, figsize=(9, 2.8)); axs[0].plot(kayip_e); axs[0].set_title("eğitim kaybı"); axs[0].set_xlabel("epoch"); axs[0].grid(alpha=.3)
        axs[1].plot(auc_d, color="C2"); axs[1].set_title(f"doğrulama AUC (son {auc_d[-1]:.3f}, en iyi {max(auc_d):.3f})"); axs[1].set_xlabel("epoch"); axs[1].grid(alpha=.3); plt.suptitle(f"{ad}  ({time.time()-t0:.0f} s)"); plt.tight_layout(); plt.show()
    return max(auc_d)

def test_et(model, ad, esik=0.5): return rapor(olasilik_hesapla(model, Xt), y[i_test], esik, ad)
print("egit() ve test_et() hazır")
''')
md("""
**GÖREV 4.** `nn.Flatten()` ile başlayan bir MLP kurun: 2304 → 128 (ReLU) → 32 (ReLU) → 1. 20 epoch eğitin, test edin.

Minik örnek: `nn.Sequential(nn.Flatten(), nn.Linear(100, 8), nn.ReLU(), nn.Linear(8, 1))`. Son katman 1 çıkışlı (kusur skoru); sigmoid'i `rapor` kendisi uygular.
""")
gorev('''
torch.manual_seed(0)
ysa2 = nn.Sequential(nn.Flatten(), nn.Linear(____, 128), nn.ReLU(), nn.Linear(128, ____), nn.ReLU(), nn.Linear(32, ____))
print("parametre:", sum(p.numel() for p in ysa2.parameters()))
egit(ysa2, epoch=20, ad="YSA-2 MLP"); SONUC["YSA-2 (piksel MLP)"] = test_et(ysa2, "YSA-2 (piksel MLP)")
# KONTROL: parametre 299 201. Eğitim kaybı sıfıra iner ama doğrulama AUC birkaç epoch sonra düşmeye/dalgalanmaya başlar → EZBER. Test AUC ≈ 0.82–0.85.
''', '''
torch.manual_seed(0)
ysa2 = nn.Sequential(nn.Flatten(), nn.Linear(2304, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))
print("parametre:", sum(p.numel() for p in ysa2.parameters()))
egit(ysa2, epoch=20, ad="YSA-2 MLP"); SONUC["YSA-2 (piksel MLP)"] = test_et(ysa2, "YSA-2 (piksel MLP)")
# KONTROL: parametre 299 201. Eğitim kaybı sıfıra iner ama doğrulama AUC birkaç epoch sonra düşmeye/dalgalanmaya başlar → EZBER. Test AUC ≈ 0.82–0.85.
''')
md("""
**GÖREV 5 — Deney: ezberle mücadele.** Aynı MLP'ye `nn.Dropout(0.5)` ekleyin (Flatten'dan sonra ve ilk ReLU'dan sonra). Doğrulama eğrisi nasıl değişti? Deney Defteri 1'e yazın.

Soru: 1 784 görüntü, 299 bin parametre. Ezber neden kaçınılmaz? Aynı çatlak 5 piksel sağda olsa MLP için 'aynı şey' mi?
""")
gorev('''
torch.manual_seed(0)
ysa2d = nn.Sequential(nn.Flatten(), nn.Dropout(____), nn.Linear(2304, 128), nn.ReLU(), nn.Dropout(____), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))
egit(ysa2d, epoch=20, ad="YSA-2 + dropout"); SONUC["YSA-2 + dropout"] = test_et(ysa2d, "YSA-2 + dropout")
''', '''
torch.manual_seed(0)
ysa2d = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(2304, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))
egit(ysa2d, epoch=20, ad="YSA-2 + dropout"); SONUC["YSA-2 + dropout"] = test_et(ysa2d, "YSA-2 + dropout")
# CEVAP: Dropout eğitim kaybını yükseltir, doğrulama eğrisini daha geç/az bozar; test AUC benzer ya da biraz iyi. Ezberin asıl nedeni: MLP için her piksel ayrı bir girdi — 5 piksel kaymış çatlak tamamen farklı bir girdi vektörüdür; 1 784 örnek tüm konumları öğretmeye yetmez. Çözüm: konumdan bağımsız filtre = CNN.
''')
md("""
### Deney Defteri 1 — YSA-2
| Model | Parametre | En iyi doğrulama AUC | Test AUC | Doğrulama eğrisi nasıl? |
|---|---|---|---|---|
| MLP | | | | |
| MLP + dropout | | | | |
""")
md("""
## 5. DÖ-1: 2-Boyutlu CNN
Konvolüsyon katmanı 3×3'lük küçük bir filtreyi görüntünün her yerinde kaydırır: sol üstteki çatlağı tanıyan filtre sağ alttakini de tanır. Her blok: `Conv2d(giriş kanal, çıkış kanal, 3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` (boyutu yarıya indirir).

Boyut takibi: 1×48×48 → blok1 (16 kanal) → 16×24×24 → blok2 (32) → 32×12×12 → blok3 (64) → 64×6×6 → Flatten → **64·6·6 = 2304** → Linear(2304 → 64) → Linear(64 → 1).

**GÖREV 6.** Boşlukları şemaya göre doldurun ve 20 epoch eğitin.
""")
gorev('''
def blok(giris, cikis): return [nn.Conv2d(giris, cikis, 3, padding=1), nn.BatchNorm2d(cikis), nn.ReLU(), nn.MaxPool2d(2)]
torch.manual_seed(0)
cnn = nn.Sequential(*blok(1, 16), *blok(16, ____), *blok(____, 64),
                    nn.Flatten(), nn.Dropout(0.3), nn.Linear(____, 64), nn.ReLU(), nn.Linear(64, 1))
print("parametre:", sum(p.numel() for p in cnn.parameters()))
egit(cnn, epoch=20, ad="DÖ-1 CNN"); SONUC["DÖ-1 (CNN)"] = test_et(cnn, "DÖ-1 (CNN)")
# KONTROL: parametre 171 105 (MLP'den az); test AUC ≈ 0.85–0.87; eşik 0.5'te yanlış alarm MLP'nin yarısı.
''', '''
def blok(giris, cikis): return [nn.Conv2d(giris, cikis, 3, padding=1), nn.BatchNorm2d(cikis), nn.ReLU(), nn.MaxPool2d(2)]
torch.manual_seed(0)
cnn = nn.Sequential(*blok(1, 16), *blok(16, 32), *blok(32, 64),
                    nn.Flatten(), nn.Dropout(0.3), nn.Linear(2304, 64), nn.ReLU(), nn.Linear(64, 1))
print("parametre:", sum(p.numel() for p in cnn.parameters()))
egit(cnn, epoch=20, ad="DÖ-1 CNN"); SONUC["DÖ-1 (CNN)"] = test_et(cnn, "DÖ-1 (CNN)")
# KONTROL: parametre 171 105 (MLP'den az); test AUC ≈ 0.85–0.87; eşik 0.5'te yanlış alarm MLP'nin yarısı.
''')
md("""
**GÖREV 7 — Deney: kaç blok, kaç kanal?** `cnn_kur(kanallar)` hazır: `cnn_kur((8, 16))` iki blok, `cnn_kur((16, 32, 64))` üç blok. En az 3 ayar deneyin, Deney Defteri 2'ye yazın.
""")
kod('''
def cnn_kur(kanallar=(16, 32, 64)):
    torch.manual_seed(0); katmanlar, g, boyut = [], 1, 48
    for k in kanallar: katmanlar += blok(g, k); g = k; boyut //= 2
    return nn.Sequential(*katmanlar, nn.Flatten(), nn.Dropout(0.3), nn.Linear(g*boyut*boyut, 64), nn.ReLU(), nn.Linear(64, 1))
''')
gorev('''
for kanallar in [(8, 16), ____, ____]:
    m = cnn_kur(kanallar); en_iyi = egit(m, epoch=20, ciz=False)
    print(f"bloklar {str(kanallar):16s} parametre {sum(p.numel() for p in m.parameters()):7d} | en iyi doğrulama AUC {en_iyi:.3f} | test AUC {roc_auc_score(y[i_test], olasilik_hesapla(m, Xt)):.3f}")
''', '''
for kanallar in [(8, 16), (16, 32, 64), (32, 64, 128), (16, 32, 64, 64)]:
    m = cnn_kur(kanallar); en_iyi = egit(m, epoch=20, ciz=False)
    print(f"bloklar {str(kanallar):16s} parametre {sum(p.numel() for p in m.parameters()):7d} | en iyi doğrulama AUC {en_iyi:.3f} | test AUC {roc_auc_score(y[i_test], olasilik_hesapla(m, Xt)):.3f}")
# CEVAP: Ayarlar arası fark küçük (0.85–0.88) ve tohuma göre sıra değişebilir — küçük veride 'daha büyük ağ = daha iyi' kuralı yoktur. 48 piksel görüntüde 4. blok 3×3'e iner; daha derin gitmek anlamsız.
''')
md("""
### Deney Defteri 2 — DÖ-1 CNN
| Bloklar (kanallar) | Parametre | En iyi doğrulama AUC | Test AUC | Süre |
|---|---|---|---|---|
| (8, 16) | | | | |
| (16, 32, 64) | | | | |
| | | | | |
""")
md("""
## 6. DÖ-2: veri artırma ve eşik seçimi
**Veri artırma:** bir çatlak sağa-sola çevrilince de çatlaktır. Her partiyi rastgele çevirerek 'bedava' yeni örnekler üretiriz.

**GÖREV 8.** `artir` fonksiyonunu tamamlayın (yatay çevirme `flip(3)`, dikey çevirme `flip(2)`), CNN'i bununla eğitin.

Minik örnek: `if torch.rand(1) < 0.5: xb = xb.flip(3)` → partiyi %50 ihtimalle yatay çevirir.
""")
gorev('''
def artir(xb):
    if torch.rand(1) < 0.5: xb = xb.flip(____)        # yatay çevir
    if torch.rand(1) < 0.5: xb = xb.flip(____)        # dikey çevir
    return xb
cnn2 = cnn_kur((16, 32, 64))
egit(cnn2, epoch=30, artir=____, ad="DÖ-2 CNN + artırma"); SONUC["DÖ-2 (CNN + artırma)"] = test_et(cnn2, "DÖ-2 (CNN + artırma)")
# KONTROL: test AUC ≈ 0.86–0.88; doğrulama eğrisi daha kararlı. Küçük ama tutarlı kazanç.
''', '''
def artir(xb):
    if torch.rand(1) < 0.5: xb = xb.flip(3)           # yatay çevir
    if torch.rand(1) < 0.5: xb = xb.flip(2)           # dikey çevir
    return xb
cnn2 = cnn_kur((16, 32, 64))
egit(cnn2, epoch=30, artir=artir, ad="DÖ-2 CNN + artırma"); SONUC["DÖ-2 (CNN + artırma)"] = test_et(cnn2, "DÖ-2 (CNN + artırma)")
# KONTROL: test AUC ≈ 0.86–0.88; doğrulama eğrisi daha kararlı. Küçük ama tutarlı kazanç.
''')
md("""
**GÖREV 9 — Eşik seçimi.** Panel üreticisi için kusurlu hücreyi **kaçırmak** pahalı (sahada güç kaybı, garanti), yanlış alarm ucuz (ek kontrol). `test_et`'i 0.5, 0.3 ve 0.2 eşikleriyle çağırın; kusurluların yakalanma oranı ile yanlış alarm oranının nasıl değiştiğini Deney Defteri 3'e yazın. Siz hangi eşiği seçerdiniz, neden?
""")
gorev('''
for esik in (0.5, ____, ____):
    test_et(cnn2, f"CNN + artırma, eşik {esik}", esik=esik)
''', '''
for esik in (0.5, 0.3, 0.2):
    test_et(cnn2, f"CNN + artırma, eşik {esik}", esik=esik)
# CEVAP: Eşik düştükçe yakalanan kusurlu oranı artar, yanlış alarm da artar. Kaçırma 10–20 kat pahalıysa 0.2–0.3 mantıklı: kusurluların %80–90'ı yakalanır, sağlamların %25–35'i ek kontrole gider.
''')
md("""
### Deney Defteri 3 — Eşik
| Eşik | Kusurluların yakalanma oranı | Sağlamlarda yanlış alarm | Yorum |
|---|---|---|---|
| 0.5 | | | |
| 0.3 | | | |
| 0.2 | | | |
""")
md("""
## 7. Karşılaştırma, karışıklık matrisi ve 'ağ nereye bakıyor?'
**GÖREV 10.** `SONUC`'u çubuk grafikle çizin; `cnn2` için eşik 0.3 ile karışıklık matrisini gösterin (hazır `karisiklik(p, esik, baslik)`).
""")
kod('''
def karisiklik(p, esik, baslik=""):
    ConfusionMatrixDisplay(confusion_matrix(y[i_test], (np.asarray(p) > esik).astype(int)), display_labels=SINIFLAR).plot(cmap="Blues"); plt.title(baslik); plt.show()
''')
gorev('''
plt.figure(figsize=(7, 3)); plt.barh(list(SONUC.____()), list(SONUC.____())); plt.xlim(0.5, 0.95); plt.xlabel("test AUC"); plt.grid(alpha=.3, axis="x"); plt.show()
p_cnn2 = olasilik_hesapla(cnn2, Xt)
karisiklik(p_cnn2, esik=____, baslik="CNN + artırma, eşik 0.3")
''', '''
plt.figure(figsize=(7, 3)); plt.barh(list(SONUC.keys()), list(SONUC.values())); plt.xlim(0.5, 0.95); plt.xlabel("test AUC"); plt.grid(alpha=.3, axis="x"); plt.show()
p_cnn2 = olasilik_hesapla(cnn2, Xt)
karisiklik(p_cnn2, esik=0.3, baslik="CNN + artırma, eşik 0.3")
''')
md("""
**Değiştirmeden çalıştırın — ağ nereye bakıyor? (kapatma testi)** Görüntünün 8×8'lik bir parçasını gri ile kapatıp modelin kusur olasılığının ne kadar düştüğüne bakıyoruz; parçayı kaydırarak bir harita çıkıyor. Parlak bölge = 'burayı kapatınca model kusuru göremiyor' = kararı veren bölge. Çatlağın üstünde parlamasını bekleriz.

**Dikkat edin:** bazı hücrelerde harita çatlağı değil, **koyu köşeyi** ya da koyu bir kenarı işaret eder. Model 'koyu köşe = kusurlu' gibi bir **kısayol** öğrenmiş olabilir (kusurlu hücrelerin bir kısmında köşe kırığı var). Bu, 14. haftadaki 'model doğru şeye mi bakıyor?' sorusudur: AUC iyi olsa da sahada farklı kamera/kadrajda bu kısayol çöker. Tartışma sorusu 4'e not alın.
""")
kod('''
def kapatma_haritasi(model, x, parca=8, adim=4):
    model.eval(); taban = torch.sigmoid(model(x[None]).squeeze()).item(); H = np.zeros((48, 48)); S = np.zeros((48, 48))
    with torch.no_grad():
        for r in range(0, 48 - parca + 1, adim):
            for c in range(0, 48 - parca + 1, adim):
                xk = x.clone(); xk[:, r:r+parca, c:c+parca] = 0.0                       # 0 = eğitim ortalaması (ölçekli veri)
                dusus = taban - torch.sigmoid(model(xk[None]).squeeze()).item(); H[r:r+parca, c:c+parca] += dusus; S[r:r+parca, c:c+parca] += 1
    return H/np.maximum(S, 1), taban
kusurlu_idx = np.where((y[i_test] == 1) & (p_cnn2 > 0.6))[0][:6]
fig, axs = plt.subplots(2, 6, figsize=(12, 4.2))
for k, i in enumerate(kusurlu_idx):
    harita, taban = kapatma_haritasi(cnn2, Xt[i])
    axs[0, k].imshow(G[i_test[i]], cmap="gray"); axs[0, k].set_title(f"p = {taban:.2f}", fontsize=9); axs[0, k].axis("off")
    axs[1, k].imshow(G[i_test[i]], cmap="gray"); axs[1, k].imshow(np.clip(harita, 0, None), cmap="hot", alpha=.6); axs[1, k].axis("off")
plt.suptitle("Üst: kusurlu hücre · Alt: kapatınca kararı en çok değiştiren bölgeler (parlak)", fontsize=10); plt.tight_layout(); plt.show()
''')
md("""
**GÖREV 11 — Kaçanlar.** Modelin 'sağlam' dediği (p < 0.3) ama uzmanın 'kusurlu' dediği 6 hücreyi çizin; başlığa modelin p'sini ve uzmanın olasılığını yazın. Bunlar gerçekten belirsiz mi (uzman 0.67), yoksa açık çatlak mı?

Minik örnek: `np.where((p_cnn2 < 0.3) & (y[i_test] == 1))[0][:6]`
""")
gorev('''
kacan = np.where((p_cnn2 < ____) & (y[i_test] == ____))[0][:6]
fig, axs = plt.subplots(1, 6, figsize=(12, 2.4))
for ax, i in zip(axs, kacan): ax.imshow(G[i_test[i]], cmap="gray"); ax.set_title(f"model {p_cnn2[i]:.2f} / uzman {olasilik[i_test[i]]:.2f}", fontsize=8); ax.axis("off")
plt.show()
''', '''
kacan = np.where((p_cnn2 < 0.3) & (y[i_test] == 1))[0][:6]
fig, axs = plt.subplots(1, 6, figsize=(12, 2.4))
for ax, i in zip(axs, kacan): ax.imshow(G[i_test[i]], cmap="gray"); ax.set_title(f"model {p_cnn2[i]:.2f} / uzman {olasilik[i_test[i]]:.2f}", fontsize=8); ax.axis("off")
plt.show()
# CEVAP: Bir kısmı uzmanın 0.67 verdiği belirsiz hücreler; bir kısmı ince çatlaklar — 48 piksele küçültünce 1–2 piksel kalıyor. Daha yüksek çözünürlük (ve daha çok veri) burada kazandırır.
''')
md("""
### Deney Defteri 4 — Genel karşılaştırma
| Model | Girdi | Parametre | Test AUC | Kusurlu yakalama (eşik 0.3) |
|---|---|---|---|---|
| YSA-1 sklearn | 2 özellik | | | |
| YSA-2 MLP | 2 304 piksel | | | |
| DÖ-1 CNN | 2 304 piksel | | | |
| DÖ-2 CNN + artırma | 2 304 piksel | | | |

**Tartışma soruları (kısa cevap):**
1. MLP'de doğrulama eğrisi neden düşmeye başladı, CNN'de neden düşmedi?
2. CNN'in 'bir filtre her yerde aynı' ilkesi bu veride neden işe yaradı?
3. Mono ve poli hücrelerde AUC ayrı hesaplansa fark çıkar mı? (Bonus'ta deneyin.) Fark çıkarsa modeli sahaya koymadan önce ne yaparsınız?
4. Kapatma haritasında model bazı hücrelerde çatlağa değil koyu köşeye bakıyordu. Bu neden tehlikeli? Nasıl önlenir? (İpucu: köşeleri kırpmak, veri artırma, daha çok veri.)

## 8. Bonus (isteğe bağlı)
- **Alt grup:** `tip[i_test] == "mono"` maskesiyle mono ve poli için ayrı AUC hesaplayın.
- **Temiz etiketler:** Yalnızca uzmanın 0 ve 1 dediği hücrelerle test edin (`olasilik[i_test]` 0 ya da 1). AUC yükseliyor mu — daha iyi model mi, daha kolay sınav mı?
- **Gürültü:** `Xt + 0.3*torch.randn_like(Xt)` ile test edin; hangi model daha dayanıklı?

## Teslim
Çalıştırılmış defter (Deney Defterleri dolu, tartışma soruları cevaplı) → *Dosya → İndir → .ipynb*, ad: `AdSoyad_GunesHucresi.ipynb`. Puanlama: görevler çalışıyor 50, deney defterleri 30, tartışma 20.
""")

def defter(cevapli):
    nb = nbf.v4.new_notebook()
    for tur, ic in H:
        if tur == "md": nb.cells.append(nbf.v4.new_markdown_cell(ic))
        elif tur == "kod": nb.cells.append(nbf.v4.new_code_cell(ic))
        else:
            o, c = ic; nb.cells.append(nbf.v4.new_code_cell(("# ✅ CEVAP\n" + c) if cevapli else ("# ✏️ GÖREV — boşlukları (____) doldurun\n" + o)))
    if cevapli: nb.cells.insert(1, nbf.v4.new_markdown_cell("> **EĞİTMEN SÜRÜMÜ — cevaplar doldurulmuş.** Öğrenci sürümü: `Gunes_Hucresi_Uygulama_OGRENCI.ipynb`."))
    return nb
nbf.write(defter(False), "Gunes_Hucresi_Uygulama_OGRENCI.ipynb"); nbf.write(defter(True), "Gunes_Hucresi_Uygulama_CEVAPLI.ipynb"); print("defterler yazıldı")
