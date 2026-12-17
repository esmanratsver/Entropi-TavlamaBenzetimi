# %%
import sys, matplotlib, pandas
print("Hazır! Python", sys.version.split()[0], "| matplotlib", matplotlib.__version__, "| pandas", pandas.__version__)

# %%
# %%
import math
from pathlib import Path

def read_tsp(path):
    coords = {}
    in_section = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line in ("EOF", "TOUR_SECTION"):
            if line == "EOF":
                break
            continue
        if line == "NODE_COORD_SECTION":
            in_section = True
            continue
        if in_section:
            parts = line.split()
            coords[int(parts[0])] = (float(parts[1]), float(parts[2]))
    return coords

def read_tour(path):
    tour = []
    in_section = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "TOUR_SECTION":
            in_section = True
            continue
        if line in ("-1", "EOF"):
            break
        if in_section:
            tour.append(int(line))
    return tour

def euc_2d(p1, p2):
    return int(math.hypot(p1[0] - p2[0], p1[1] - p2[1]) + 0.5)

def tour_length(coords, tour):
    total = 0
    n = len(tour)
    for i in range(n):
        a = coords[tour[i]]
        b = coords[tour[(i + 1) % n]]
        total += euc_2d(a, b)
    return total

b_coords = read_tsp("data/berlin52.tsp")
b_tour = read_tour("data/berlin52.opt.tour")
print("berlin52 optimum uzunluk:", tour_length(b_coords, b_tour), "(beklenen: 7542)")

k_coords = read_tsp("data/kroA100.tsp")
k_tour = read_tour("data/kroA100.opt.tour")
print("kroA100 optimum uzunluk:", tour_length(k_coords, k_tour), "(beklenen: 21282)")
# %%
import random
import time
import matplotlib.pyplot as plt
import pandas as pd

OPT_KROA100 = 21282
k_coords = read_tsp("data/kroA100.tsp")
ids = sorted(k_coords.keys())
idx_map = {cid: i for i, cid in enumerate(ids)}
n = len(ids)
dist = [[0] * n for _ in range(n)]
for i in range(n):
    for j in range(i + 1, n):
        d = euc_2d(k_coords[ids[i]], k_coords[ids[j]])
        dist[i][j] = dist[j][i] = d

def fast_length(tour_idx):
    return sum(dist[tour_idx[i]][tour_idx[(i + 1) % n]] for i in range(n))

def gap_pct(val, opt):
    return (val - opt) / opt * 100.0

def order_crossover(p1, p2, rng):
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b] = p1[a:b]
    fill = [x for x in p2 if x not in child[a:b]]
    pos = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[pos]
            pos += 1
    return child

def mutate_tour(tour, rng, mut_rate=0.25):
    nxt = tour[:]
    if rng.random() < mut_rate:
        i, j = sorted(rng.sample(range(1, n), 2))
        if j - i > 1:
            nxt[i:j] = nxt[i:j][::-1]
        else:
            nxt[i], nxt[j] = nxt[j], nxt[i]
    return nxt

def run_ga(seed=42, pop_size=80, generations=250, elite_k=4, mut_rate=0.25):
    rng = random.Random(seed)
    base = list(range(n))
    pop = []
    for _ in range(pop_size):
        ind = base[:]
        rng.shuffle(ind)
        pop.append(ind)

    best_ind = min(pop, key=fast_length)
    best_len = fast_length(best_ind)

    for _ in range(generations):
        scored = sorted(((fast_length(ind), ind) for ind in pop), key=lambda x: x[0])
        if scored[0][0] < best_len:
            best_len, best_ind = scored[0][0], scored[0][1][:]

        new_pop = [x[1][:] for x in scored[:elite_k]]
        while len(new_pop) < pop_size:
            p1 = min(rng.sample(scored, 3), key=lambda x: x[0])[1]
            p2 = min(rng.sample(scored, 3), key=lambda x: x[0])[1]
            child = order_crossover(p1, p2, rng)
            new_pop.append(mutate_tour(child, rng, mut_rate=mut_rate))
        pop = new_pop

    return best_len

t0 = time.perf_counter()
ga_vals = [run_ga(seed=300 + k) for k in range(10)]
ga_dt = time.perf_counter() - t0

ga_mean = sum(ga_vals) / len(ga_vals)
print(f"Genetik Algoritma (10 koşu) -> en iyi: {min(ga_vals)}, ort: {ga_mean:.1f}, sapma: {gap_pct(ga_mean, OPT_KROA100):.2f}%, süre: {ga_dt:.2f}s")

df_prev = pd.read_csv("kroA100_sonuclar.csv")
df_ga = pd.DataFrame([{
    "Yöntem / Ayar": "Genetik algoritma",
    "En iyi": int(min(ga_vals)),
    "Ortalama": round(ga_mean, 1),
    "Std": round(float(pd.Series(ga_vals).std(ddof=1)), 1),
    "Sapma (%)": round(gap_pct(ga_mean, OPT_KROA100), 2),
    "Süre (s)": round(ga_dt, 2),
}])
df_all = pd.concat([df_prev, df_ga], ignore_index=True)
print(df_all.to_string(index=False))
df_all.to_csv("kroA100_sonuclar_ga_dahil.csv", index=False, encoding="utf-8-sig")
# %%
