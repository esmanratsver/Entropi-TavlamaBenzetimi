# 1. Kütüphaneler ve sabitler
import math, random, time                      # Matematik, rastgelelik ve süre ölçümü
from pathlib import Path                       # Dosya/klasör yolları
import matplotlib.pyplot as plt                # Grafik çizimi
import pandas as pd                            # Tablo ve CSV işlemleri

DATA_DIR, GRAPH_DIR = Path("data"), Path("grafikler")  # Klasör yolları
OPT_BERLIN52, OPT_KROA100 = 7542, 21282                # Resmi optimum değerler


# 2. Veri okuma
def read_tsp(path):                            # .tsp dosyasından şehir (x, y) koordinatlarını okur
    coords, active = {}, False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line == "NODE_COORD_SECTION": active = True  # Koordinatlar burada başlar
        elif line in ("EOF", "DISPLAY_DATA_SECTION"): break
        elif active and len(line.split()) >= 3:
            p = line.split()
            coords[int(p[0])] = (float(p[1]), float(p[2]))  # {id: (x, y)}
    return coords

def read_tour(path):                           # .opt.tour dosyasından optimum tur sırasını okur
    tour, active = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line == "TOUR_SECTION": active = True        # Tur sırası burada başlar
        elif line in ("-1", "EOF"): break
        elif active and line.lstrip("-").isdigit() and int(line) > 0:
            tour.append(int(line))
    return tour


# 3. Mesafe, uzunluk ve sapma
def euc_2d(p1, p2):                            # Yuvarlanmış Öklid mesafesi (TSPLIB EUC_2D)
    return int(math.hypot(p1[0] - p2[0], p1[1] - p2[1]) + 0.5)

def tour_length(coords, tour):                 # Şehir ID listesinin kapalı tur uzunluğu
    n = len(tour)
    return sum(euc_2d(coords[tour[i]], coords[tour[(i + 1) % n]]) for i in range(n))

def build_dist_matrix(coords):                 # Hızlı hesap için simetrik mesafe matrisi
    ids = sorted(coords)
    idx_map = {cid: i for i, cid in enumerate(ids)}  # Şehir ID -> 0..n-1 indeksi
    n = len(ids)
    dist = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dist[i][j] = dist[j][i] = euc_2d(coords[ids[i]], coords[ids[j]])
    return ids, idx_map, dist

def fast_length(dist, tour_idx):               # Matris üzerinden hızlı tur uzunluğu
    n = len(tour_idx)
    return sum(dist[tour_idx[i]][tour_idx[(i + 1) % n]] for i in range(n))

def gap_pct(value, optimum):                   # Optimuma göre yüzde sapma
    return (value - optimum) / optimum * 100.0


# 4. Başlangıç rotası (NN) ve yerel arama (2-opt)
def nearest_neighbor(coords, start_city):      # Her adımda en yakın şehre giden başlangıç turu
    unvisited = set(coords) - {start_city}
    tour, curr = [start_city], start_city
    while unvisited:
        nxt = min(unvisited, key=lambda c: euc_2d(coords[curr], coords[c]))
        tour.append(nxt); unvisited.remove(nxt); curr = nxt
    return tour

def two_opt_fast(dist, tour_idx):              # Kesişen kenarları ters çevirerek turu kısaltır
    tour, n, improved = tour_idx[:], len(tour_idx), True
    while improved:
        improved = False
        for i in range(n - 1):
            last_j = n - 2 if i == 0 else n - 1
            a, b = tour[i], tour[i + 1]
            for j in range(i + 2, last_j + 1):
                c, d = tour[j], tour[0] if j + 1 == n else tour[j + 1]
                if dist[a][c] + dist[b][d] < dist[a][b] + dist[c][d]:  # Kısalma varsa uygula
                    tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                    b, improved = tour[i + 1], True
    return tour, fast_length(dist, tour)


# 5. Tavlama Benzetimi (SA)
def run_sa(dist, init_idx_tour, seed=42, move="2opt", schedule="geom",
           t_start=120.0, t_min=0.01, alpha=0.9995, max_iter=15000,
           reheat_every=0, reheat_temp=35.0, polish=False):
    rng = random.Random(seed)                  # Sabit tohum (tekrarlanabilirlik)
    n = len(init_idx_tour)
    curr = best = init_idx_tour[:]
    curr_len = best_len = fast_length(dist, curr)
    temp, lin_step, history = t_start, (t_start - t_min) / max(1, max_iter), []

    for it in range(1, max_iter + 1):
        cand = None
        if move == "swap":                     # İki şehri yer değiştir
            i, j = sorted(rng.sample(range(n), 2))
            cand = curr[:]; cand[i], cand[j] = cand[j], cand[i]
            delta = fast_length(dist, cand) - curr_len
        else:                                  # 2-opt kenar değişimi
            i, j = sorted(rng.sample(range(n), 2))
            if j - i < 2 or (i == 0 and j == n - 1):
                history.append(best_len); continue
            a, b, c, d = curr[i], curr[i + 1], curr[j], curr[(j + 1) % n]
            delta = (dist[a][c] + dist[b][d]) - (dist[a][b] + dist[c][d])

        # İyiyse kesin, kötüyse Metropolis olasılığıyla kabul et
        if delta <= 0 or (temp > 1e-9 and rng.random() < math.exp(-delta / temp)):
            if cand is None: curr[i + 1 : j + 1] = curr[i + 1 : j + 1][::-1]
            else: curr = cand
            curr_len += delta
            if curr_len < best_len: best, best_len = curr[:], curr_len

        # Sıcaklığı düşür, gerekiyorsa yeniden ısıt (reheat)
        temp = max(t_min, temp * alpha if schedule == "geom" else temp - lin_step)
        if reheat_every > 0 and it % reheat_every == 0 and it < max_iter:
            temp = max(temp, reheat_temp)
        history.append(best_len)

    if polish:                                 # İsteğe bağlı son 2-opt iyileştirme
        best, best_len = two_opt_fast(dist, best)
        if history: history[-1] = best_len
    return best, best_len, history


# 6. Genetik Algoritma (GA)
def order_crossover(p1, p2, rng):              # Geçerli tur üreten sıralı çaprazlama (OX)
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n; child[a:b] = p1[a:b]   # İlk ebeveynden parça al
    fill = [x for x in p2 if x not in set(p1[a:b])]  # Kalanı ikinci ebeveynden sırayla doldur
    pos = 0
    for i in range(n):
        if child[i] is None: child[i], pos = fill[pos], pos + 1
    return child

def mutate_tour(tour, rng, mut_rate=0.25):     # Alt dizi tersleme veya iki şehir takası
    nxt = tour[:]
    if rng.random() < mut_rate:
        i, j = sorted(rng.sample(range(len(nxt)), 2))
        if j - i > 1: nxt[i:j] = nxt[i:j][::-1]
        else: nxt[i], nxt[j] = nxt[j], nxt[i]
    return nxt

def run_ga(dist, n, seed=42, pop_size=80, generations=250, elite_k=4, mut_rate=0.25):
    rng = random.Random(seed)
    pop = [rng.sample(range(n), n) for _ in range(pop_size)]  # Rastgele başlangıç popülasyonu
    best_ind = min(pop, key=lambda ind: fast_length(dist, ind))
    best_len = fast_length(dist, best_ind)
    for _ in range(generations):
        scored = sorted(((fast_length(dist, ind), ind) for ind in pop), key=lambda x: x[0])
        if scored[0][0] < best_len: best_len, best_ind = scored[0][0], scored[0][1][:]
        new_pop = [x[1][:] for x in scored[:elite_k]]         # En iyi bireyleri koru (elitizm)
        while len(new_pop) < pop_size:
            p1 = min(rng.sample(scored, 3), key=lambda x: x[0])[1]  # 3'lü turnuva seçimi
            p2 = min(rng.sample(scored, 3), key=lambda x: x[0])[1]
            new_pop.append(mutate_tour(order_crossover(p1, p2, rng), rng, mut_rate))
        pop = new_pop
    return best_ind, best_len


# 7. Grafikler ve tablo
def save_fig(name):                            # Grafiği PNG kaydedip kapatır
    plt.tight_layout(); plt.savefig(GRAPH_DIR / name, dpi=150); plt.close()

def plot_tour(coords, cities, length, name, title, color="#2c5aa0", grid=False, lbl_city="Şehirler", lbl_start="Başlangıç şehri"):
    xs = [coords[c][0] for c in cities] + [coords[cities[0]][0]]  # Kapalı tur X
    ys = [coords[c][1] for c in cities] + [coords[cities[0]][1]]  # Kapalı tur Y
    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, "-o", color=color, markersize=3.5, linewidth=1.1, label=lbl_city)
    plt.scatter([xs[0]], [ys[0]], color="red", s=45, zorder=5, label=lbl_start)  # Başlangıç noktası
    plt.title(title); plt.xlabel("X koordinatı"); plt.ylabel("Y koordinatı")
    if grid: plt.grid(True, linestyle="-", alpha=0.25)
    plt.legend(); save_fig(name)

def plot_results(k_coords, k_opt, best_cities, best_len, exp_results, exp_histories, nn_vals, opt2_vals, ga_vals):
    # 0. Optimum tur grafiği (referans 21282, %0.00 sapma)
    plot_tour(k_coords, k_opt, OPT_KROA100, "00_optimum_tur.png",
              f"Grafik 1: kroA100 en iyi tur = {OPT_KROA100} (optimumdan sapma %0.00)", grid=True)
    # 1. Kodun bulduğu en iyi tur grafiği
    plot_tour(k_coords, best_cities, best_len, "01_en_iyi_tur.png",
              f"kroA100 En İyi Tur | Uzunluk: {best_len} | Sapma: %{gap_pct(best_len, OPT_KROA100):.2f}",
              color="tab:blue", lbl_city="En iyi tur", lbl_start="Başlangıç")

    # 2. Yakınsama grafiği (ortalama + en iyi-en kötü bandı)
    h_mat = pd.DataFrame(exp_histories["SA-2opt-reheat"])
    iters = range(1, len(h_mat.columns) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(iters, h_mat.mean(axis=0), label="10 koşu ortalaması", linewidth=1.5)
    plt.fill_between(iters, h_mat.min(axis=0), h_mat.max(axis=0), alpha=0.25, label="En iyi - en kötü aralığı")
    plt.axhline(OPT_KROA100, color="green", linestyle="--", label=f"Optimum ({OPT_KROA100})")
    plt.title("kroA100 Yakınsama Grafiği"); plt.xlabel("İterasyon"); plt.ylabel("Tur Uzunluğu"); plt.legend()
    save_fig("02_yakinsama.png")

    # 3. alpha parametresi karşılaştırma (boxplot)
    alpha_keys = ["SA-2opt-geom-a0.9990", "SA-2opt-geom-a0.9995", "SA-2opt-geom-a0.9998"]
    plt.figure(figsize=(8, 5))
    plt.boxplot([[gap_pct(v, OPT_KROA100) for v in exp_results[k][0]] for k in alpha_keys], tick_labels=alpha_keys)
    plt.title("alpha Karşılaştırması"); plt.xlabel("Ayar"); plt.ylabel("Sapma (%)")
    save_fig("03_parametre_karsilastirma.png")

    # 4. Yöntem karşılaştırma (boxplot)
    comp_names = ["NN", "NN + 2-opt", "GA", "SA-swap", "SA-2opt (reheat)"]
    comp_gaps = [
        [gap_pct(v, OPT_KROA100) for v in nn_vals], [gap_pct(v, OPT_KROA100) for v in opt2_vals],
        [gap_pct(v, OPT_KROA100) for v in ga_vals], [gap_pct(v, OPT_KROA100) for v in exp_results["SA-swap-geom"][0]],
        [gap_pct(v, OPT_KROA100) for v in exp_results["SA-2opt-reheat"][0]],
    ]
    plt.figure(figsize=(9, 5)); plt.boxplot(comp_gaps, tick_labels=comp_names)
    plt.title("Yöntem Karşılaştırması"); plt.xlabel("Yöntem"); plt.ylabel("Sapma (%)"); plt.xticks(rotation=15)
    save_fig("04_yontem_karsilastirma.png")

def print_table(rows, optimum):                # Sonuçları terminale hizalı tablo olarak basar
    header = f"{'Yöntem / Ayar':<24} | {'En İyi':>8} | {'Ortalama':>9} | {'Std':>7} | {'En İyi Sapma':>12} | {'Süre (s)':>8}"
    line = "-" * len(header)
    print(f"\n{line}\n{f'kroA100 TABLO (Optimum: {optimum})':^{len(header)}}\n{line}\n{header}\n{line}")
    for r in rows:
        print(f"{r['Yöntem / Ayar']:<24} | {r['En iyi']:>8} | {r['Ortalama']:>9.1f} | {r['Std']:>7.1f} | {r['En iyi sapma (%)']:>11.2f}% | {r['Süre (s)']:>8.2f}")
    print(line)


# 8. Ana akış
def main():
    GRAPH_DIR.mkdir(exist_ok=True)             # grafikler klasörünü oluştur

    # Veri okuma ve optimum doğrulama
    b_coords, b_opt = read_tsp(DATA_DIR / "berlin52.tsp"), read_tour(DATA_DIR / "berlin52.opt.tour")
    k_coords, k_opt = read_tsp(DATA_DIR / "kroA100.tsp"), read_tour(DATA_DIR / "kroA100.opt.tour")
    print(f"berlin52: {tour_length(b_coords, b_opt)} (beklenen {OPT_BERLIN52}) | kroA100: {tour_length(k_coords, k_opt)} (beklenen {OPT_KROA100})")

    # Mesafe matrisi ve 10 başlangıç NN rotası
    ids, idx_map, dist = build_dist_matrix(k_coords)
    nn_idx_tours = [[idx_map[c] for c in nearest_neighbor(k_coords, s)] for s in list(k_coords)[:10]]

    # Taban çizgileri: NN ve NN + 2-opt
    t0 = time.perf_counter(); nn_vals, nn_dt = [fast_length(dist, t) for t in nn_idx_tours], time.perf_counter() - t0
    t0 = time.perf_counter(); opt2_vals, opt2_dt = [two_opt_fast(dist, t)[1] for t in nn_idx_tours], time.perf_counter() - t0

    # 7 farklı SA ayarı
    experiments = {
        "SA-swap-geom":         dict(move="swap", schedule="geom",   alpha=0.9995, reheat_every=0,    polish=False),
        "SA-2opt-geom-a0.9990": dict(move="2opt", schedule="geom",   alpha=0.9990, reheat_every=0,    polish=False),
        "SA-2opt-geom-a0.9995": dict(move="2opt", schedule="geom",   alpha=0.9995, reheat_every=0,    polish=False),
        "SA-2opt-geom-a0.9998": dict(move="2opt", schedule="geom",   alpha=0.9998, reheat_every=0,    polish=False),
        "SA-2opt-linear":       dict(move="2opt", schedule="linear", alpha=0.9995, reheat_every=0,    polish=False),
        "SA-2opt-reheat":       dict(move="2opt", schedule="geom",   alpha=0.9995, reheat_every=5000, reheat_temp=35.0, polish=False),
        "SA-2opt-reheat+2opt":  dict(move="2opt", schedule="geom",   alpha=0.9998, reheat_every=5000, reheat_temp=35.0, polish=True),
    }

    # Her SA ayarını 10 tohumla koş ve en iyi turu sakla
    exp_results, exp_histories = {}, {}
    best_idx_tour, best_len = None, float("inf")
    for label, kw in experiments.items():
        t0, vals, hists = time.perf_counter(), [], []
        for k in range(10):
            idx_tour, len_k, hist_k = run_sa(dist, nn_idx_tours[k], seed=200 + k, **kw)
            vals.append(len_k); hists.append(hist_k)
            if len_k < best_len: best_len, best_idx_tour = len_k, idx_tour[:]
        exp_results[label] = (vals, time.perf_counter() - t0)
        exp_histories[label] = hists

    # GA kıyaslaması (10 koşu)
    t0 = time.perf_counter(); ga_vals, ga_dt = [run_ga(dist, len(ids), seed=300 + k)[1] for k in range(10)], time.perf_counter() - t0

    # Özet tablo, CSV ve grafiklerin kaydı
    rows = []
    def add_row(name, vals, dt):
        s = pd.Series(vals)
        rows.append({"Yöntem / Ayar": name, "En iyi": int(s.min()), "Ortalama": round(float(s.mean()), 1),
                     "Std": round(float(s.std(ddof=1)), 1), "En iyi sapma (%)": round(gap_pct(float(s.min()), OPT_KROA100), 2), "Süre (s)": round(dt, 2)})
    add_row("En yakın komşu", nn_vals, nn_dt); add_row("En yakın komşu + 2-opt", opt2_vals, opt2_dt)
    for label, (vals, dt) in exp_results.items(): add_row(label, vals, dt)
    add_row("Genetik algoritma", ga_vals, ga_dt)

    print_table(rows, OPT_KROA100)
    pd.DataFrame(rows).to_csv("kroA100_sonuclar_ga_dahil.csv", index=False, encoding="utf-8-sig")
    plot_results(k_coords, k_opt, [ids[i] for i in best_idx_tour], best_len, exp_results, exp_histories, nn_vals, opt2_vals, ga_vals)

if __name__ == "__main__":
    main()