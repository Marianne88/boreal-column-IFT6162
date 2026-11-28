"""Tasiapik Valley ground temperatures (Nordicana D70): hourly fixed-width -> daily CSV."""
import glob, re, numpy as np, pandas as pd

def read(site):
    f = glob.glob(f"raw/tasiapik/{site}/*Temperature_2014_2019.txt")[0]
    L = [l.rstrip("\n") for l in open(f, encoding="latin-1")]
    depths = [float(x.replace(",", ".")) for x in L[0].split()]
    n = len(depths)
    times, rows = [], []
    for l in L[1:]:
        m = re.match(r"^\s*(\d{4}-\d\d-\d\d \d\d:\d\d):", l)
        if not m: continue
        times.append(m.group(1))
        o = m.end()
        vals = []
        for i in range(n):
            s = l[o + 8 * i: o + 8 * (i + 1)].strip()
            vals.append(float(s.replace(",", ".")) if s else np.nan)
        rows.append(vals)
    df = pd.DataFrame(rows, index=pd.to_datetime(times, format="%Y-%m-%d %H:%M"), columns=depths)
    return df

if __name__ == "__main__":
    for site in ["LH", "LLS", "MS", "T"]:
        df = read(site)
        d = df.resample("1D").mean()
        d[df.resample("1D").count() < 18] = np.nan
        d.index.name = "date"
        d.to_csv(f"proc/tasiapik_{site}_daily.csv", float_format="%.3f")
        print(f"== {site}: {d.index[0].date()} to {d.index[-1].date()}  n={len(d)}  depths {list(d.columns)}")
        print("   coverage", {k: round(v, 2) for k, v in d.notna().mean().items()})
        for y in range(2014, 2019):
            sub = d[(d.index >= f"{y}-09-01") & (d.index < f"{y+1}-09-01")]
            if sub.notna().sum().max() < 300: continue
            print(f"   Sep{y}-Aug{y+1}: Tmax " + " ".join(f"{z}:{v:.1f}" for z, v in sub.max().items()))
            print(f"                 Tmin " + " ".join(f"{z}:{v:.1f}" for z, v in sub.min().items()))
            print(f"                 Tmean " + " ".join(f"{z}:{v:.2f}" for z, v in sub.mean().items()))
