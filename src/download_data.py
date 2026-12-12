"""Скачивает справочники городов и регионов России (открытые данные, репозитории hflabs/city и hflabs/region)."""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/hflabs/{0}/master/{0}.csv"
DATA = Path(__file__).resolve().parents[1] / "data"
DATA.mkdir(exist_ok=True)
for name in ("city", "region"):
    urlretrieve(BASE.format(name), DATA / f"{name}.csv")
    print("Сохранено:", DATA / f"{name}.csv")
