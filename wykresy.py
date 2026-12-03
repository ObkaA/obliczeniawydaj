"""
Wykresy do sprawozdania (punkt 8) z plikow CSV zapisanych przez bb.exe:
  --gantt PLIK     -> wykres Gantta najlepszego rozwiazania       (bb ... --gantt gantt.csv)
  --zbieznosc PLIK -> UB i LB w czasie                             (bb ... --ub-log zbieznosc.csv)
  --profil PLIK    -> profil obciazenia watkow / procesow MPI      (bb ... --profile profil.csv)

Przyklad:
  python wykresy.py --gantt gantt.csv --zbieznosc zbieznosc.csv --profil profil.csv --tytul "tai20_10_0, ws, 8 watkow"
Wynik: pliki PNG w biezacym folderze (albo w --wyjscie). Wymaga: pip install matplotlib
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")   # bez okna - tylko zapis do pliku
import matplotlib.pyplot as plt

# kolory (paleta z jednolitego systemu wykresow; tekst w odcieniach szarosci, nie w kolorze serii)
NIEBIESKI = "#257de0"
POMARANCZOWY = "#f47230"
TEKST = "#191919"
TEKST2 = "#666666"
SIATKA = "#e6e6e6"
TLO = "#ffffff"

plt.rcParams.update({
    "font.size": 10, "text.color": TEKST, "axes.labelcolor": TEKST2, "axes.edgecolor": SIATKA,
    "xtick.color": TEKST2, "ytick.color": TEKST2, "axes.facecolor": TLO, "figure.facecolor": TLO,
    "axes.spines.top": False, "axes.spines.right": False,
})


def wczytaj(plik):
    with open(plik, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def zapisz(fig, sciezka):
    fig.tight_layout()
    fig.savefig(sciezka, dpi=200)
    plt.close(fig)
    print("zapisano:", sciezka)


def wykres_gantta(plik, wyjscie, tytul):
    wiersze = wczytaj(plik)
    maszyny = sorted({int(w["maszyna"]) for w in wiersze})
    cmax = max(int(w["koniec"]) for w in wiersze)
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(maszyny) + 1.4))
    for w in wiersze:
        m, start, koniec = int(w["maszyna"]), int(w["start"]), int(w["koniec"])
        # odstep 2 jednostek wysokosci miedzy maszynami i cienka biala krawedz miedzy zadaniami
        ax.barh(m, koniec - start, left=start, height=0.7, color=NIEBIESKI, edgecolor=TLO, linewidth=1)
        if koniec - start >= cmax * 0.018:   # numer zadania tylko tam, gdzie sie miesci
            ax.text((start + koniec) / 2, m, w["zadanie"], ha="center", va="center", color="white", fontsize=7)
    ax.set_yticks(maszyny)
    ax.set_yticklabels([f"M{m + 1}" for m in maszyny])
    ax.invert_yaxis()   # maszyna 1 na gorze
    ax.set_xlabel("czas")
    ax.set_xlim(0, cmax * 1.01)
    ax.axvline(cmax, color=TEKST2, linewidth=1, linestyle="--")
    ax.text(cmax, -0.9, f" Cmax = {cmax}", color=TEKST, ha="right", va="bottom", fontsize=9)
    ax.set_title(f"Harmonogram najlepszego rozwiazania{' - ' + tytul if tytul else ''}", loc="left", color=TEKST)
    ax.grid(axis="x", color=SIATKA, linewidth=0.8)
    ax.set_axisbelow(True)
    zapisz(fig, os.path.join(wyjscie, "gantt.png"))


def schodki(punkty, koniec):
    """Wartosc obowiazuje od chwili zmiany do nastepnej zmiany - wykres schodkowy."""
    punkty = sorted(punkty)
    xs, ys = [], []
    for i, (t, v) in enumerate(punkty):
        nastepny = punkty[i + 1][0] if i + 1 < len(punkty) else koniec
        xs += [t, nastepny]
        ys += [v, v]
    return xs, ys


def wykres_zbieznosci(plik, wyjscie, tytul):
    wiersze = wczytaj(plik)
    ub = [(float(w["czas_ms"]) / 1000, int(w["wartosc"])) for w in wiersze if w["rodzaj"] == "UB"]
    lb = [(float(w["czas_ms"]) / 1000, int(w["wartosc"])) for w in wiersze if w["rodzaj"] == "LB"]
    koniec = max(t for t, _ in ub + lb)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for dane, kolor, nazwa in ((ub, NIEBIESKI, "UB (najlepsze znalezione rozwiazanie)"),
                               (lb, POMARANCZOWY, "LB (dolne ograniczenie)")):
        xs, ys = schodki(dane, koniec)
        ax.plot(xs, ys, color=kolor, linewidth=2, label=nazwa)
        ax.text(koniec * 1.01, ys[-1] + (6 if dane is ub else -6), nazwa.split(" ")[0], color=TEKST,
                va="center", fontsize=9)
    ostatnia_poprawa = min(t for t, v in ub if v == min(v2 for _, v2 in ub))   # pierwsze pojawienie sie optimum
    ax.axvline(ostatnia_poprawa, color=TEKST2, linewidth=1, linestyle=":")
    ax.text(ostatnia_poprawa, ax.get_ylim()[1], " znalezienie optimum", color=TEKST2, va="top", fontsize=8)
    ax.set_xlabel("czas [s]")
    ax.set_ylabel("Cmax")
    ax.set_xlim(0, koniec * 1.08)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(color=SIATKA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Zbieznosc UB i LB{' - ' + tytul if tytul else ''}", loc="left", color=TEKST)
    zapisz(fig, os.path.join(wyjscie, "zbieznosc.png"))


def wykres_profilu(plik, wyjscie, tytul):
    wiersze = wczytaj(plik)
    wykonawcy = sorted({int(w["wykonawca"]) for w in wiersze})
    koniec = max(float(w["koniec_ms"]) for w in wiersze) / 1000
    fig, ax = plt.subplots(figsize=(11, 0.4 * len(wykonawcy) + 1.4))
    for w in wykonawcy:
        # przedzialy pracy tego wykonawcy (polaczone, zeby wykres nie mial tysiecy prostokatow)
        przedzialy = sorted((float(r["start_ms"]) / 1000, float(r["koniec_ms"]) / 1000)
                            for r in wiersze if int(r["wykonawca"]) == w)
        polaczone = []
        for s, k in przedzialy:
            if polaczone and s - polaczone[-1][1] <= koniec * 0.001:
                polaczone[-1][1] = max(polaczone[-1][1], k)
            else:
                polaczone.append([s, k])
        ax.broken_barh([(s, k - s) for s, k in polaczone], (w - 0.35, 0.7), color=NIEBIESKI)
        zajetosc = sum(k - s for s, k in przedzialy) / koniec * 100 if koniec > 0 else 0
        ax.text(koniec * 1.01, w, f"{zajetosc:.0f}%", va="center", color=TEKST, fontsize=8)
    ax.set_yticks(wykonawcy)
    ax.set_yticklabels([str(w) for w in wykonawcy])
    ax.set_ylabel("watek / proces")
    ax.invert_yaxis()
    ax.set_xlabel("czas [s]   (niebieski - praca, przerwa - bezczynnosc; z prawej: % czasu pracy)")
    ax.set_xlim(0, koniec * 1.07)
    ax.grid(axis="x", color=SIATKA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Profil obciazenia{' - ' + tytul if tytul else ''}", loc="left", color=TEKST)
    zapisz(fig, os.path.join(wyjscie, "profil.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Wykresy z plikow CSV programu bb")
    p.add_argument("--gantt", help="CSV z opcji --gantt")
    p.add_argument("--zbieznosc", help="CSV z opcji --ub-log")
    p.add_argument("--profil", help="CSV z opcji --profile")
    p.add_argument("--tytul", default="", help="dopisek do tytulow, np. instancja i algorytm")
    p.add_argument("--wyjscie", default=".", help="folder na pliki PNG")
    a = p.parse_args()
    os.makedirs(a.wyjscie, exist_ok=True)
    if a.gantt:
        wykres_gantta(a.gantt, a.wyjscie, a.tytul)
    if a.zbieznosc:
        wykres_zbieznosci(a.zbieznosc, a.wyjscie, a.tytul)
    if a.profil:
        wykres_profilu(a.profil, a.wyjscie, a.tytul)
    if not (a.gantt or a.zbieznosc or a.profil):
        p.print_help()
