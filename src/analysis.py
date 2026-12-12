"""Где разместить логистические хабы? Анализ покрытия населения городов России (реальные данные).

Задача: выбрать k городов-хабов так, чтобы в радиусе R км от них оказалось максимум населения.
Хабы можно размещать только в городах от 250 тыс. жителей. Сравниваем наивную стратегию («ставим хабы в самых крупных городах») с жадным алгоритмом максимального покрытия.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

RADIUS_KM = 300      # радиус «доставки на следующий день»
K_MAX = 30
MIN_HUB_POP = 250_000   # хаб реалистично размещать только в городе от 250 тыс. жителей


def load() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(ROOT / "data" / "city.csv")
    log = {"raw_rows": len(raw)}
    df = raw.copy()
    df["name"] = df.city.fillna(df.region)                 # у Москвы и Санкт-Петербурга поле city пустое
    df = df.dropna(subset=["geo_lat", "geo_lon", "population"])
    df = df[df.population > 0].drop_duplicates("fias_id")
    df = df.rename(columns={"geo_lat": "lat", "geo_lon": "lon"})
    df["lon_plot"] = np.where(df.lon < 0, df.lon + 360, df.lon)   # Чукотка за антимеридианом
    df = df[["name", "region", "federal_district", "population", "lat", "lon", "lon_plot", "timezone"]]
    df = df.sort_values("population", ascending=False).reset_index(drop=True)
    log["clean_rows"] = len(df)
    log["total_population"] = int(df.population.sum())
    return df, log


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    dlat = la[:, None] - la[None, :]
    dlon = lo[:, None] - lo[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def eda(df: pd.DataFrame) -> None:
    n = len(df)
    print(f"Городов: {n}, население: {df.population.sum():,.0f}")
    print("Топ-5:", df.head(5)[["name", "population"]].values.tolist())
    print("Доля 10 крупнейших городов в населении выборки: %.1f %%" % (df.population.head(10).sum() / df.population.sum() * 100))
    print("Медианный город: %.0f чел." % df.population.median())
    fd = df.groupby("federal_district").agg(cities=("name", "size"), population=("population", "sum"),
                                              median_city=("population", "median"))
    fd["share"] = (fd.population / fd.population.sum()).round(3)
    fd = fd.sort_values("population", ascending=False)
    print(fd)
    fd.to_csv(ROOT / "reports" / "federal_districts.csv")
    # закон Ципфа: log(population) ~ log(rank)
    rank = np.arange(1, n + 1)
    slope, _ = np.polyfit(np.log(rank[:300]), np.log(df.population.values[:300]), 1)
    print("Наклон rank-size (300 крупнейших): %.2f" % slope)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(rank, df.population, ".", ms=4)
    ax[0].set_title("Распределение городов по размеру (log-log)"); ax[0].set_xlabel("Ранг города"); ax[0].set_ylabel("Население")
    fd.population.iloc[::-1].div(1e6).plot.barh(ax=ax[1], title="Население по федеральным округам, млн")
    ax[1].set_ylabel("")
    plt.tight_layout(); plt.savefig(FIG / "city_size_distribution.png", dpi=150); plt.close()


def coverage_sets(dist: np.ndarray, radius: float) -> np.ndarray:
    return dist <= radius      # cov[i, j] = True, если город j в радиусе от хаба i


def naive(cov: np.ndarray, pop: np.ndarray, k: int) -> list[int]:
    return list(np.argsort(-pop)[:k])          # города уже отсортированы по населению, но не полагаемся на это


def greedy(cov: np.ndarray, pop: np.ndarray, k: int) -> list[int]:
    covered = np.zeros(cov.shape[1], dtype=bool)
    chosen: list[int] = []
    for _ in range(k):
        gain = (cov & ~covered) @ pop           # прирост покрытого населения для каждого кандидата
        gain[pop < MIN_HUB_POP] = -1            # кандидаты — только крупные города
        gain[chosen] = -1
        best = int(np.argmax(gain))
        chosen.append(best)
        covered |= cov[best]
    return chosen


def covered_share(cov: np.ndarray, pop: np.ndarray, hubs: list[int]) -> float:
    return pop[cov[hubs].any(axis=0)].sum() / pop.sum()


def main() -> None:
    df, log = load()
    print("Очистка данных:", log)
    eda(df)

    pop = df.population.values.astype(float)
    dist = haversine_matrix(df.lat.values, df.lon.values)
    cov = coverage_sets(dist, RADIUS_KM)

    # сравнение стратегий
    ks = range(1, K_MAX + 1)
    res = pd.DataFrame({"k": list(ks),
                        "naive": [covered_share(cov, pop, naive(cov, pop, k)) for k in ks],
                        "greedy": [covered_share(cov, pop, greedy(cov, pop, k)) for k in ks]})
    res["gain_pp"] = (res.greedy - res.naive) * 100
    print(f"\nПокрытие населения в радиусе {RADIUS_KM} км:")
    print(res.set_index("k").loc[[3, 5, 10, 15, 20, 30]].round(3))
    res.round(4).to_csv(ROOT / "reports" / "coverage_by_k.csv", index=False)
    plt.figure(figsize=(8, 4.5))
    plt.plot(res.k, res.naive * 100, marker="o", label="Хабы в самых крупных городах")
    plt.plot(res.k, res.greedy * 100, marker="o", label="Жадный алгоритм покрытия")
    plt.xlabel("Число хабов"); plt.ylabel("Покрытое население, %"); plt.legend()
    plt.title(f"Покрытие населения городов России в радиусе {RADIUS_KM} км")
    plt.tight_layout(); plt.savefig(FIG / "coverage_curve.png", dpi=150); plt.close()

    #  рекомендуемые хабы (k = 15)
    K = 15
    hubs = greedy(cov, pop, K)
    marg, covered = [], np.zeros(len(df), dtype=bool)
    for h in hubs:
        new = cov[h] & ~covered
        marg.append(pop[new].sum()); covered |= cov[h]
    rec = pd.DataFrame({"hub": df.name.values[hubs], "region": df.region.values[hubs],
                        "federal_district": df.federal_district.values[hubs],
                        "new_population_covered": np.array(marg).astype(int)})
    rec["cumulative_share"] = (rec.new_population_covered.cumsum() / pop.sum()).round(3)
    print(f"\nРекомендуемые хабы (k={K}):\n", rec)
    rec.to_csv(ROOT / "reports" / f"recommended_hubs_k{K}.csv", index=False)
    print("Совпадение с топ-%d по населению: %d городов" % (K, len(set(hubs) & set(naive(cov, pop, K)))))

    # непокрытые города
    near = dist[hubs].min(axis=0)
    df["nearest_hub_km"] = near
    under = df[(near > RADIUS_KM) & (df.population >= 50_000)].sort_values("population", ascending=False)
    print(f"\nГородов от 50 тыс. вне радиуса {RADIUS_KM} км от хабов: {len(under)} (население {under.population.sum():,.0f})")
    print(under[["name", "region", "population", "nearest_hub_km"]].head(8).round(0))
    under[["name", "region", "federal_district", "population", "nearest_hub_km"]].round(0).to_csv(
        ROOT / "reports" / "underserved_cities.csv", index=False)
    by_fd = df[df.nearest_hub_km > RADIUS_KM].groupby("federal_district").population.sum().sort_values(ascending=False)
    print("Непокрытое население по округам:\n", by_fd)

    # чувствительность к радиусу
    sens = []
    for r in (200, 300, 500):
        c = coverage_sets(dist, r)
        sens.append({"radius_km": r, "k_for_80pct": next((k for k in range(1, 61) if covered_share(c, pop, greedy(c, pop, k)) >= 0.8), None),
                     "coverage_k15": covered_share(c, pop, greedy(c, pop, 15))})
    sens = pd.DataFrame(sens); print("\nЧувствительность к радиусу:\n", sens.round(3))
    sens.round(3).to_csv(ROOT / "reports" / "radius_sensitivity.csv", index=False)

    # карта
    plt.figure(figsize=(11, 5.5))
    c = np.where(near <= RADIUS_KM, "#9ecae1", "#fb6a4a")
    plt.scatter(df.lon_plot, df.lat, s=np.sqrt(df.population) / 12, c=c, alpha=0.7, linewidths=0)
    plt.scatter(df.lon_plot.values[hubs], df.lat.values[hubs], marker="*", s=220, c="#08306b", edgecolors="white", label="Хаб")
    for h in hubs:
        plt.annotate(df.name[h], (df.lon_plot[h], df.lat[h]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    plt.title(f"{K} хабов: города в радиусе {RADIUS_KM} км (голубые) и вне радиуса (красные)")
    plt.xlabel("Долгота"); plt.ylabel("Широта"); plt.legend(loc="lower left")
    plt.tight_layout(); plt.savefig(FIG / "hubs_map.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
