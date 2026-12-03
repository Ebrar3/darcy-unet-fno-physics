"""
Basit 2B Darcy akışı sayısal çözücüsü (sonlu farklar).

Denklem:  -div( a(x,y) * grad u(x,y) ) = beta     [0,1]x[0,1] karesinde
Sınır:    u = 0 (karenin dört kenarında)

a : geçirgenlik (giriş haritası),  u : basınç (çıkış haritası)

Bu dosya iki iş görür:
  1) Hız karşılaştırması için "klasik çözücü" (projede istenen referans).
  2) PDEBench ile aynı biçimde (anahtarlar: nu, tensor) küçük bir test
     dosyası üretmek; böylece asıl veri inmeden kod denenebilir.
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def rastgele_gecirgenlik(n, rng, dusuk=0.1, yuksek=1.0, puruzsuzluk=4.0):
    """Pürüzsüz rastgele alan üretip eşikler: iki değerli (kaya / kum) harita."""
    kx = np.fft.fftfreq(n) * n
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    spektrum = (KX**2 + KY**2 + puruzsuzluk**2) ** (-2.0)
    gurultu = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    alan = np.real(np.fft.ifft2(np.sqrt(spektrum) * gurultu))
    return np.where(alan > 0, yuksek, dusuk).astype(np.float32)


def darcy_coz(a, beta=1.0):
    """a: (n,n) hücre merkezli geçirgenlik. Dönüş: u (n,n) basınç."""
    n = a.shape[0]
    h = 1.0 / n
    a = a.astype(np.float64)
    # Komşu hücreler arasındaki yüzeyde harmonik ortalama
    def yuz(a1, a2):
        return 2 * a1 * a2 / (a1 + a2)

    idx = np.arange(n * n).reshape(n, n)
    satir, sutun, deger = [], [], []
    diag = np.zeros((n, n))
    for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        komsu = np.roll(np.roll(a, -di, 0), -dj, 1)
        k = yuz(a, komsu) / h**2
        # Sınır: hayalet hücrede u = -u_iç  => yüzeyde u=0, katsayı 2*a/h^2
        if di == 1:
            k[-1, :] = 2 * a[-1, :] / h**2
        if di == -1:
            k[0, :] = 2 * a[0, :] / h**2
        if dj == 1:
            k[:, -1] = 2 * a[:, -1] / h**2
        if dj == -1:
            k[:, 0] = 2 * a[:, 0] / h**2
        diag += k
        ic = np.ones((n, n), bool)
        if di == 1: ic[-1, :] = False
        if di == -1: ic[0, :] = False
        if dj == 1: ic[:, -1] = False
        if dj == -1: ic[:, 0] = False
        hedef = np.roll(np.roll(idx, -di, 0), -dj, 1)
        satir.append(idx[ic]); sutun.append(hedef[ic]); deger.append(-k[ic])
    satir.append(idx.ravel()); sutun.append(idx.ravel()); deger.append(diag.ravel())
    A = sp.csr_matrix((np.concatenate(deger), (np.concatenate(satir), np.concatenate(sutun))),
                      shape=(n * n, n * n))
    b = np.full(n * n, beta)
    u = spla.spsolve(A.tocsc(), b)
    return u.reshape(n, n).astype(np.float32)


def pdebench_bicimli_dosya(yol, n_ornek=200, n=128, beta=1.0, tohum=0):
    import h5py
    rng = np.random.default_rng(tohum)
    nu = np.zeros((n_ornek, n, n), np.float32)
    tensor = np.zeros((n_ornek, 1, n, n), np.float32)
    t0 = time.perf_counter()
    for i in range(n_ornek):
        nu[i] = rastgele_gecirgenlik(n, rng)
        tensor[i, 0] = darcy_coz(nu[i], beta)
    sure = (time.perf_counter() - t0) / n_ornek
    x = ((np.arange(n) + 0.5) / n).astype(np.float32)
    with h5py.File(yol, "w") as f:
        f["nu"] = nu
        f["tensor"] = tensor
        f["x-coordinate"] = x
        f["y-coordinate"] = x
    return sure


if __name__ == "__main__":
    import sys
    yol = sys.argv[1] if len(sys.argv) > 1 else "sahte_darcy.hdf5"
    sure = pdebench_bicimli_dosya(yol)
    print(f"{yol} yazıldı. Çözücü: örnek başına {sure*1000:.1f} ms (128x128, CPU)")
