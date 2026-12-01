"""
YZM0101 - Yapay Zekaya Giris
Proje: Yapay Zekayla Otegezegen Kesfi

Akis:
 1. Veriyi yukle, kontrol et
 2. Gurultu/egilim temizligi (detrend) + normalizasyon
 3. Stratified egitim / dogrulama / test ayrimi
 4. Dengesizlik cozumu (sadece egitim setinde veri artirma)
 5. Baseline (Random Forest) ve 1D CNN (PyTorch) egitimi
 6. Metrikler: precision, recall, F1, PR-AUC, karisiklik matrisi
"""

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------
# Ayarlar
# ----------------------------------------------------------------------
CSV_YOLU = "kepler_labelled_time_series.csv"
SEED = 42
EPOCH = 30
BATCH = 64
LR = 1e-3
CAPRAZ_DOGRULAMA = False  # 5 katli capraz dogrulama (uzun surer, sonuclar zaten alindi)
ISI_HARITASI = True       # modelin isik egrisinde nereye baktigini gosterir
TEK_BOLME = False         # eski tek bolmeli yontem
K_KAT = 5
DETREND_SIGMA = 50  # yavas trendi silmek icin yumusatma genisligi (zaman noktasi)

np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# 1. Veri yukleme
# ----------------------------------------------------------------------
def veri_yukle(yol):
    df = pd.read_csv(yol)
    print("Boyut:", df.shape)
    print(df["LABEL"].value_counts())

    # Kaggle Kepler verisinde etiketler: 1 = gezegen yok, 2 = gezegen var
    y = (df["LABEL"] == 2).astype(int).values
    X = df.drop(columns="LABEL").values.astype(np.float32)

    # Eksik deger varsa satirin medyani ile doldur
    if np.isnan(X).any():
        medyan = np.nanmedian(X, axis=1, keepdims=True)
        X = np.where(np.isnan(X), medyan, X)

    print(f"Gezegenli yildiz orani: {y.mean():.2%} ({y.sum()} / {len(y)})")
    return X, y


# ----------------------------------------------------------------------
# 2. On isleme
# ----------------------------------------------------------------------
def on_isle(X, sigma=DETREND_SIGMA):
    """Her yildiz icin: yavas trendi cikar, sonra z-skoru ile olcekle."""
    trend = gaussian_filter1d(X, sigma=sigma, axis=1, mode="nearest")
    temiz = X - trend
    ort = temiz.mean(axis=1, keepdims=True)
    std = temiz.std(axis=1, keepdims=True) + 1e-8
    return ((temiz - ort) / std).astype(np.float32)


def ornek_ciz(X_ham, X_temiz, y):
    """Gezegenli ve gezegensiz bir yildizin ham / temiz halini yan yana ciz."""
    i_pos = np.where(y == 1)[0][0]
    i_neg = np.where(y == 0)[0][0]
    fig, ax = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for sutun, (idx, ad) in enumerate([(i_pos, "Otegezegenli"), (i_neg, "Gezegensiz")]):
        ax[0, sutun].plot(X_ham[idx], lw=0.6)
        ax[0, sutun].set_title(f"{ad} yildiz - ham")
        ax[1, sutun].plot(X_temiz[idx], lw=0.6, color="tab:green")
        ax[1, sutun].set_title(f"{ad} yildiz - temizlenmis")
        ax[1, sutun].set_xlabel("Zaman noktasi")
    ax[0, 0].set_ylabel("Parlaklik")
    ax[1, 0].set_ylabel("Parlaklik (z-skoru)")
    plt.tight_layout()
    plt.savefig("ornek_isik_egrileri.png", dpi=150)
    plt.show()


# ----------------------------------------------------------------------
# 3-4. Ayirma ve veri artirma
# ----------------------------------------------------------------------
def artir(X_pos, hedef_adet, rng):
    """Gezegenli orneklerden kaydirma + ters cevirme + gurultu ile yeni ornek uret."""
    yeni = []
    for _ in range(hedef_adet):
        x = X_pos[rng.integers(len(X_pos))].copy()
        x = np.roll(x, rng.integers(len(x)))      # zamanda kaydir
        if rng.random() < 0.5:
            x = x[::-1].copy()                    # zamanda ters cevir
        x += rng.normal(0, 0.1, size=x.shape)     # kucuk gurultu
        yeni.append(x)
    return np.array(yeni, dtype=np.float32)


def dengele(X, y, rng):
    """Sadece EGITIM setine uygulanir: gezegenli ornek sayisini gezegensizle esitle."""
    X_pos, X_neg = X[y == 1], X[y == 0]
    eksik = len(X_neg) - len(X_pos)
    X_yeni = artir(X_pos, eksik, rng)
    X_son = np.vstack([X_neg, X_pos, X_yeni])
    y_son = np.concatenate([np.zeros(len(X_neg)), np.ones(len(X_pos) + eksik)])
    sira = rng.permutation(len(y_son))
    return X_son[sira], y_son[sira].astype(np.float32)


# ----------------------------------------------------------------------
# 5. Modeller
# ----------------------------------------------------------------------
class IsikEgrisiCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.govde = nn.Sequential(
            nn.Conv1d(1, 16, 11, padding=5), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 11, padding=5), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),  # dusus nerede olursa olsun yakalar
        )
        self.bas = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(64, 1))

    def forward(self, x):
        return self.bas(self.govde(x)).squeeze(1)


def tahmin_olasiligi(model, X):
    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(X).unsqueeze(1).to(DEVICE)
        return torch.sigmoid(model(t)).cpu().numpy()


def cnn_egit(X_egitim, y_egitim, X_val, y_val, verbose=True):
    model = IsikEgrisiCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    kayip_fn = nn.BCEWithLogitsLoss()

    veri = TensorDataset(torch.from_numpy(X_egitim).unsqueeze(1), torch.from_numpy(y_egitim))
    yukleyici = DataLoader(veri, batch_size=BATCH, shuffle=True)

    en_iyi_ap, en_iyi_agirlik = -1.0, None
    kayiplar, val_ap = [], []

    for ep in range(1, EPOCH + 1):
        model.train()
        toplam = 0.0
        for xb, yb in yukleyici:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            kayip = kayip_fn(model(xb), yb)
            kayip.backward()
            opt.step()
            toplam += kayip.item() * len(xb)
        kayiplar.append(toplam / len(veri))

        ap = average_precision_score(y_val, tahmin_olasiligi(model, X_val))
        val_ap.append(ap)
        if ap > en_iyi_ap:
            en_iyi_ap, en_iyi_agirlik = ap, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"Epoch {ep:02d} | kayip {kayiplar[-1]:.4f} | dogrulama PR-AUC {ap:.3f}")

    model.load_state_dict(en_iyi_agirlik)
    return model, kayiplar, val_ap


def en_iyi_esik(y_true, olasilik):
    """Dogrulama setinde F1'i en yuksek yapan karar esigini bul."""
    p, r, esikler = precision_recall_curve(y_true, olasilik)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return esikler[np.argmax(f1)]


# ----------------------------------------------------------------------
# 6. Degerlendirme
# ----------------------------------------------------------------------
def degerlendir(ad, y_true, olasilik, esik):
    tahmin = (olasilik >= esik).astype(int)
    print(f"\n===== {ad} (esik = {esik:.2f}) =====")
    print(classification_report(
        y_true, tahmin, target_names=["Yalanci Alarm", "Otegezegen Var"], zero_division=0
    ))
    print("PR-AUC:", round(average_precision_score(y_true, olasilik), 3))
    return confusion_matrix(y_true, tahmin)


def sonuc_grafikleri(kayiplar, val_ap, y_test, p_cnn, p_rf, cm_cnn):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    ax[0].plot(kayiplar, label="Egitim kaybi")
    ax[0].plot(val_ap, label="Dogrulama PR-AUC")
    ax[0].set_xlabel("Epoch")
    ax[0].set_title("CNN egitim sureci")
    ax[0].legend()

    for ad, p in [("CNN", p_cnn), ("Random Forest", p_rf)]:
        pr, rc, _ = precision_recall_curve(y_test, p)
        ax[1].plot(rc, pr, label=f"{ad} (AP={average_precision_score(y_test, p):.2f})")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision-Recall egrisi (test)")
    ax[1].legend()

    ConfusionMatrixDisplay(cm_cnn, display_labels=["Yalanci", "Gezegen"]).plot(
        ax=ax[2], colorbar=False
    )
    ax[2].set_title("CNN karisiklik matrisi (test)")

    plt.tight_layout()
    plt.savefig("sonuclar.png", dpi=150)
    plt.show()


# ----------------------------------------------------------------------
# Bir bolme icin: RF + CNN egit, test parcasinda tahmin uret
# ----------------------------------------------------------------------
def bir_kat_calistir(X_gec, y_gec, X_test, rng, verbose=False):
    X_egt, X_val, y_egt, y_val = train_test_split(
        X_gec, y_gec, test_size=0.20, stratify=y_gec, random_state=SEED
    )

    rf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED
    )
    rf.fit(X_egt, y_egt)
    esik_rf = en_iyi_esik(y_val, rf.predict_proba(X_val)[:, 1])
    p_rf = rf.predict_proba(X_test)[:, 1]

    X_dengeli, y_dengeli = dengele(X_egt, y_egt, rng)
    model, kayiplar, val_ap = cnn_egit(X_dengeli, y_dengeli, X_val, y_val, verbose=verbose)
    esik_cnn = en_iyi_esik(y_val, tahmin_olasiligi(model, X_val))
    p_cnn = tahmin_olasiligi(model, X_test)

    return {"CNN": (p_cnn, esik_cnn), "Random Forest": (p_rf, esik_rf)}, kayiplar, val_ap, model


# ----------------------------------------------------------------------
# Tek bolme (onceki yontem)
# ----------------------------------------------------------------------
def tek_bolme(X, y):
    rng = np.random.default_rng(SEED)
    X_gec, X_test, y_gec, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    tahminler, kayiplar, val_ap, _ = bir_kat_calistir(X_gec, y_gec, X_test, rng, verbose=True)
    for ad in ["Random Forest", "CNN"]:
        p, esik = tahminler[ad]
        cm = degerlendir(ad, y_test, p, esik)
        if ad == "CNN":
            cm_cnn = cm
    sonuc_grafikleri(kayiplar, val_ap, y_test, tahminler["CNN"][0],
                     tahminler["Random Forest"][0], cm_cnn)


# ----------------------------------------------------------------------
# K katli capraz dogrulama
# ----------------------------------------------------------------------
def capraz_dogrulama(X, y):
    """Her yildiz tam bir kez test katinda yer alir; sonuclarin ortalamasi ve oynamasi raporlanir."""
    skf = StratifiedKFold(n_splits=K_KAT, shuffle=True, random_state=SEED)
    metrikler = {ad: {"precision": [], "recall": [], "f1": [], "pr_auc": []}
                 for ad in ["CNN", "Random Forest"]}
    toplam_cm = {ad: np.zeros((2, 2), dtype=int) for ad in metrikler}

    for kat, (gec_idx, test_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n##### KAT {kat}/{K_KAT} (test: {len(test_idx)} yildiz, "
              f"{y[test_idx].sum()} gezegenli) #####")
        torch.manual_seed(SEED + kat)
        rng = np.random.default_rng(SEED + kat)
        tahminler, _, _, _ = bir_kat_calistir(X[gec_idx], y[gec_idx], X[test_idx], rng)
        y_te = y[test_idx]

        for ad, (p, esik) in tahminler.items():
            tahmin = (p >= esik).astype(int)
            m = metrikler[ad]
            m["precision"].append(precision_score(y_te, tahmin, zero_division=0))
            m["recall"].append(recall_score(y_te, tahmin, zero_division=0))
            m["f1"].append(f1_score(y_te, tahmin, zero_division=0))
            m["pr_auc"].append(average_precision_score(y_te, p))
            toplam_cm[ad] += confusion_matrix(y_te, tahmin, labels=[0, 1])
            print(f"  {ad:14s} precision {m['precision'][-1]:.2f} | recall {m['recall'][-1]:.2f} "
                  f"| F1 {m['f1'][-1]:.2f} | PR-AUC {m['pr_auc'][-1]:.2f}")

    # Ozet tablo
    print(f"\n===== {K_KAT} KATLI CAPRAZ DOGRULAMA OZETI (ortalama +- standart sapma) =====")
    for ad, m in metrikler.items():
        print(f"\n{ad}")
        for ad_metrik, deger in m.items():
            print(f"  {ad_metrik:10s}: {np.mean(deger):.3f} +- {np.std(deger):.3f}")
        tn, fp, fn, tp = toplam_cm[ad].ravel()
        print(f"  Tum katlar toplami: {tp} gezegen bulundu, {fn} kacirildi, {fp} yanlis alarm")

    # Grafik: metrik basina ortalama (+ oynama cubugu)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    adlar = list(metrikler["CNN"].keys())
    x = np.arange(len(adlar))
    for i, ad in enumerate(metrikler):
        ort = [np.mean(metrikler[ad][k]) for k in adlar]
        std = [np.std(metrikler[ad][k]) for k in adlar]
        ax[0].bar(x + i * 0.35, ort, 0.35, yerr=std, capsize=4, label=ad)
    ax[0].set_xticks(x + 0.175)
    ax[0].set_xticklabels(adlar)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title(f"{K_KAT} katli capraz dogrulama (ortalama +- std)")
    ax[0].legend()

    ConfusionMatrixDisplay(toplam_cm["CNN"], display_labels=["Yalanci", "Gezegen"]).plot(
        ax=ax[1], colorbar=False
    )
    ax[1].set_title("CNN: tum katlarin toplam karisiklik matrisi")
    plt.tight_layout()
    plt.savefig("capraz_dogrulama.png", dpi=150)
    plt.show()


# ----------------------------------------------------------------------
# Isi haritasi (Class Activation Map)
# ----------------------------------------------------------------------
def isi_haritasi(model, x):
    """Modelin 'gezegen var' kararina en cok katki veren zaman noktalarini (0-1) dondurur."""
    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(x).reshape(1, 1, -1).to(DEVICE)
        ozellik = model.govde[:-1](t)                 # (1, 64, kisaltilmis_uzunluk)
        w = model.bas[2].weight                       # (1, 64): her kanalin "gezegen" agirligi
        cam = torch.relu((w.unsqueeze(-1) * ozellik).sum(dim=1))   # (1, kisaltilmis_uzunluk)
        cam = nn.functional.interpolate(
            cam.unsqueeze(1), size=x.shape[0], mode="linear", align_corners=False
        ).reshape(-1).cpu().numpy()
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


def isi_haritasi_ciz(model, X_test, y_test, p, esik, adet=4):
    """Dogru bulunan gezegenleri (ve varsa bir yalanci alarmi) isi haritasiyla ciz."""
    tp = np.where((y_test == 1) & (p >= esik))[0]
    tp = tp[np.argsort(-p[tp])][:adet]
    fp = np.where((y_test == 0) & (p >= esik))[0]
    fp = fp[np.argsort(-p[fp])][:1]
    secilen = [(i, "Dogru bulunan gezegen") for i in tp] + [(i, "Yalanci alarm") for i in fp]
    if not secilen:
        print("Gosterilecek ornek bulunamadi.")
        return

    fig, eksenler = plt.subplots(
        len(secilen), 1, figsize=(13, 2.6 * len(secilen)), sharex=True, squeeze=False
    )
    for a, (i, ad) in zip(eksenler[:, 0], secilen):
        x = X_test[i]
        cam = isi_haritasi(model, x)
        alt, ust = x.min(), x.max()
        a.imshow(cam[None, :], aspect="auto", cmap="Reds", alpha=0.6,
                 extent=[0, len(x), alt, ust], origin="lower")
        a.plot(x, lw=0.6, color="black")
        a.set_xlim(0, len(x))
        a.set_ylim(alt, ust)
        a.set_ylabel("Parlaklik (z)")
        a.set_title(f"{ad} | model olasiligi {p[i]:.2f} | en cok bakilan zaman noktasi: {int(np.argmax(cam))}")
        print(f"{ad}: olasilik {p[i]:.2f}, en cok bakilan zaman noktasi {int(np.argmax(cam))}")
    eksenler[-1, 0].set_xlabel("Zaman noktasi (kirmizi = modelin dikkat ettigi yer)")
    plt.tight_layout()
    plt.savefig("isi_haritasi.png", dpi=150)
    plt.show()


def demo_dosyalarini_kaydet(model, esik, X_test, y_test):
    """Uygulama (app.py) icin: egitilmis modeli ve birkac hazir ornek yildizi kaydet."""
    torch.save({"state_dict": model.state_dict(), "esik": float(esik)}, "model.pt")
    poz = np.where(y_test == 1)[0]
    neg = np.where(y_test == 0)[0][:30]
    idx = np.concatenate([poz, neg])
    np.savez_compressed("demo_ornekleri.npz", X=X_test[idx], y=y_test[idx])
    print(f"Kaydedildi: model.pt ve demo_ornekleri.npz ({len(poz)} gezegenli, {len(neg)} gezegensiz ornek)")


def isi_haritasi_calistir(X, y):
    rng = np.random.default_rng(SEED)
    X_gec, X_test, y_gec, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    tahminler, _, _, model = bir_kat_calistir(X_gec, y_gec, X_test, rng, verbose=True)
    p, esik = tahminler["CNN"]
    demo_dosyalarini_kaydet(model, esik, X_test, y_test)
    isi_haritasi_ciz(model, X_test, y_test, p, esik)


# ----------------------------------------------------------------------
# Ana akis
# ----------------------------------------------------------------------
def main():
    X_ham, y = veri_yukle(CSV_YOLU)
    X = on_isle(X_ham)

    if CAPRAZ_DOGRULAMA:
        capraz_dogrulama(X, y)
    if ISI_HARITASI:
        isi_haritasi_calistir(X, y)
    if TEK_BOLME:
        ornek_ciz(X_ham, X, y)
        tek_bolme(X, y)


if __name__ == "__main__":
    main()