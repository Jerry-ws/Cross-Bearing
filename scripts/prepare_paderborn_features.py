"""Step 13 v2:Paderborn 軸承資料 —— 載入、檢查、清理、特徵萃取(故障診斷用)

資料:32 顆軸承(健康 6、人工損傷 12、真實損傷 14)x 4 種工況 x 20 次 x 4 秒
  .mat 檔內含振動、馬達電流、轉速、扭矩、徑向力、溫度;這裡用振動 vibration_1(64 kHz)
  檔名:N15_M07_F10_KA01_1.mat = 轉速 1500 rpm、扭矩 0.7 Nm、徑向力 1000 N、軸承 KA01、第 1 次

任務:判斷軸承狀態 —— 健康 / 外環損傷 / 內環損傷(KB 內外環皆有,另外標記)
跨領域:人工損傷(實驗室製造)→ 真實損傷(實際運轉產生)

v2:每個 4 秒量測切成 3 段、每段 1.024 秒(65,536 點),每段算一組特徵:
  1. 時域統計特徵 14 個(和 XJTU 等資料集相同的公式)
  2. 包絡頻譜的「階次」特徵(物理特徵,跨轉速可比):
     軸承損傷會在固定頻率產生衝擊。6203 軸承的特徵頻率(依幾何計算):
       外環 BPFO ≈ 3.05 x 轉頻、內環 BPFI ≈ 4.95 x 轉頻
     用「轉頻的倍數(階次)」表示,轉速 1500 或 900 rpm 都能對齊
     → 外環、內環特徵頻率及其 2、3 倍頻的能量比例
     → 0.5～10 階的包絡頻譜(0.25 階一格),之後給模型用
  3. v2 物理特徵 pk_*:特徵頻率 ±3% 內的最高峰相對周圍雜訊(容許打滑)、內環邊帶

切分注意:同一顆軸承的片段非常相似,之後訓練/測試一定要「以軸承為單位」切分,
          否則準確率會虛高(資料洩漏)。

輸出:
  data/processed/paderborn_inspect_report.csv
  data/processed/paderborn_features_v2.csv
  results/figures/paderborn_envelope_examples.png
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.io import loadmat  # noqa: E402
from scipy.signal import butter, hilbert, sosfiltfilt  # noqa: E402
from scipy.stats import kurtosis, skew  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "Paderborn"
OUT = ROOT / "data" / "processed"
FIG = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FS = 64000
WIN = 65536                 # 1.024 秒(v2:加長 4 倍,包絡頻譜解析度約 1 Hz)
N_WIN = 3                   # 每個 4 秒量測取 3 段
SLIP = 0.03                 # 容許滾珠打滑造成的特徵頻率偏移 ±3%
BPFO, BPFI = 3.05, 4.95     # 6203 軸承特徵頻率(轉頻的倍數)
ORDER_BINS = np.arange(0.5, 10.0 + 1e-9, 0.25)
BAND = (1000, 20000)        # 包絡分析前的帶通濾波(Hz),濾掉低頻的轉動與電氣成分

HEALTHY = ["K001", "K002", "K003", "K004", "K005", "K006"]
ARTIFICIAL = ["KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09",
              "KI01", "KI03", "KI05", "KI07", "KI08"]
REAL = ["KA04", "KA15", "KA16", "KA22", "KA30", "KI04", "KI14", "KI16", "KI17", "KI18", "KI21",
        "KB23", "KB24", "KB27"]
CONDITIONS = {"N15_M07_F10": (1500, 0.7, 1000), "N09_M07_F10": (900, 0.7, 1000),
              "N15_M01_F10": (1500, 0.1, 1000), "N15_M07_F04": (1500, 0.7, 400)}

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def bearing_info(code):
    if code in HEALTHY:
        return "healthy", "健康"
    fault = {"KA": "outer", "KI": "inner", "KB": "inner+outer"}[code[:2]]
    return fault, ("人工" if code in ARTIFICIAL else "真實")


def read_vibration(path):
    """回傳 (振動訊號, 該檔所有通道名稱)"""
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    key = [k for k in m if not k.startswith("__")][0]
    Y = np.atleast_1d(m[key].Y)
    names = [str(y.Name) for y in Y]
    for y in Y:
        if str(y.Name).lower().startswith("vibration"):
            return np.asarray(y.Data, dtype=float).ravel(), names
    raise ValueError(f"找不到振動通道,現有通道:{names}")


def time_features(x):
    x = x - x.mean()
    absx = np.abs(x)
    rms = np.sqrt(np.mean(x ** 2))
    peak = absx.max()
    mean_abs = absx.mean()
    sqrt_mean = np.mean(np.sqrt(absx)) ** 2
    eps = 1e-12
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    p = spec.sum() + eps
    cen = (freqs * spec).sum() / p
    return {"std": x.std(), "rms": rms, "peak": peak, "p2p": x.max() - x.min(),
            "mean_abs": mean_abs, "kurtosis": kurtosis(x, fisher=False), "skewness": skew(x),
            "crest": peak / (rms + eps), "impulse": peak / (mean_abs + eps),
            "shape": rms / (mean_abs + eps), "clearance": peak / (sqrt_mean + eps),
            "spec_centroid": cen, "spec_std": np.sqrt(((freqs - cen) ** 2 * spec).sum() / p),
            "hf_energy_ratio": spec[freqs > 5000].sum() / p}


SOS = butter(4, BAND, btype="bandpass", fs=FS, output="sos")


def envelope_order_features(x, shaft_hz):
    env = np.abs(hilbert(sosfiltfilt(SOS, x)))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
    orders = np.fft.rfftfreq(len(env), 1 / FS) / shaft_hz
    sel = (orders >= 0.3) & (orders <= 16)
    total = spec[sel].sum() + 1e-12
    out = {}
    for name, f0 in (("bpfo", BPFO), ("bpfi", BPFI), ("shaft", 1.0)):
        for k in (1, 2, 3):
            m = np.abs(orders - k * f0) <= 0.15
            out[f"env_{name}_{k}x"] = spec[m].sum() / total
    out["env_bpfo_sum"] = sum(out[f"env_bpfo_{k}x"] for k in (1, 2, 3))
    out["env_bpfi_sum"] = sum(out[f"env_bpfi_{k}x"] for k in (1, 2, 3))
    for c in ORDER_BINS:
        m = np.abs(orders - c) <= 0.125
        out[f"envo_{c:.2f}"] = spec[m].sum() / total

    # v2 物理特徵:特徵頻率附近 ±3% 找最高峰,和周圍雜訊比(對數),容許打滑
    def prom(center):
        m = np.abs(orders - center) <= SLIP * center
        bg = (np.abs(orders - center) <= 0.8) & ~m
        if not m.any() or not bg.any():
            return 0.0
        return float(np.log10((spec[m].max() + 1e-20) / (np.median(spec[bg]) + 1e-20)))

    for name, f0 in (("bpfo", BPFO), ("bpfi", BPFI)):
        for k in (1, 2, 3):
            out[f"pk_{name}_{k}x"] = prom(k * f0)
        out[f"pk_{name}_sum"] = sum(out[f"pk_{name}_{k}x"] for k in (1, 2, 3))
    # 內環損傷會被轉軸調變 → 特徵頻率 ± 轉頻 的邊帶
    out["pk_bpfi_sideband"] = (prom(BPFI - 1) + prom(BPFI + 1)) / 2
    out["pk_bpfo_sideband"] = (prom(BPFO - 1) + prom(BPFO + 1)) / 2
    out["pk_shaft_1x"] = prom(1.0)
    out["pk_diff"] = out["pk_bpfo_sum"] - out["pk_bpfi_sum"]
    return out


def process(args):
    path, code, cond, rep = args
    try:
        x, names = read_vibration(path)
        rpm = CONDITIONS[cond][0]
        if len(x) < WIN * N_WIN:
            return None, {"path": path, "reason": f"長度不足 {len(x)}"}, None
        if not np.isfinite(x).all():
            return None, {"path": path, "reason": "含 NaN/inf"}, None
        fault, origin = bearing_info(code)
        rows = []
        for w in range(N_WIN):
            seg = x[w * WIN:(w + 1) * WIN]
            r = {"bearing": code, "fault": fault, "origin": origin, "condition": cond,
                 "rpm": rpm, "torque_nm": CONDITIONS[cond][1], "force_n": CONDITIONS[cond][2],
                 "measurement": rep, "window": w}
            r.update({f"t_{k}": v for k, v in time_features(seg).items()})
            r.update(envelope_order_features(seg, rpm / 60))
            rows.append(r)
        meta = {"path": path, "n_samples": len(x), "channels": "|".join(names)}
        return rows, None, meta
    except Exception as e:  # noqa: BLE001
        return None, {"path": path, "reason": str(e)[:200]}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if not RAW.is_dir():
        sys.exit(f"找不到 {RAW}")
    t0 = time.time()

    # ---------- 1. 檢查 ----------
    print("[1] 檢查檔案")
    jobs, report = [], []
    pat = re.compile(r"(N\d{2}_M\d{2}_F\d{2})_(K[ABI0]\d{2,3})_(\d+)\.mat")
    for code in HEALTHY + ARTIFICIAL + REAL:
        d = RAW / code
        files = sorted(d.glob("*.mat")) if d.is_dir() else []
        parsed = [pat.fullmatch(f.name) for f in files]
        conds = {}
        for f, p in zip(files, parsed):
            if p:
                conds.setdefault(p.group(1), []).append(int(p.group(3)))
                jobs.append((str(f), code, p.group(1), int(p.group(3))))
        ok = len(files) == 80 and all(len(v) == 20 for v in conds.values()) and len(conds) == 4
        fault, origin = bearing_info(code)
        report.append({"bearing": code, "fault": fault, "origin": origin, "n_files": len(files),
                       "conditions": len(conds), "status": "OK" if ok else "CHECK"})
        print(f"  {'OK ' if ok else '!! '}{code}  {origin:<2} {fault:<11} {len(files)} 檔、{len(conds)} 種工況")
    pd.DataFrame(report).to_csv(OUT / "paderborn_inspect_report.csv", index=False, encoding="utf-8-sig")

    # ---------- 2. 特徵萃取 ----------
    print(f"\n[2] 特徵萃取:{len(jobs)} 個檔案 x {N_WIN} 段,{args.workers} 個程序")
    rows, bad, metas = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (r, b, m) in enumerate(ex.map(process, jobs, chunksize=4), 1):
            if r:
                rows += r
                metas.append(m)
            if b:
                bad.append(b)
            if i % 400 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s")
    if bad:
        pd.DataFrame(bad).to_csv(OUT / "paderborn_bad_files.csv", index=False, encoding="utf-8-sig")
        print(f"  [注意] {len(bad)} 個檔案有問題已略過,見 paderborn_bad_files.csv")
        for b in bad[:5]:
            print(f"    {Path(b['path']).name}:{b['reason']}")
    else:
        print("  沒有壞檔")
    if metas:
        lens = pd.Series([m["n_samples"] for m in metas])
        print(f"  振動長度:{lens.min()}～{lens.max()} 點(約 {lens.median() / FS:.2f} 秒);"
              f"通道:{metas[0]['channels'].replace('|', ', ')}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "paderborn_features_v2.csv", index=False, encoding="utf-8-sig")

    # ---------- 3. 合理性檢查 ----------
    print(f"\n[3] 特徵表:{len(df)} 列 x {df.shape[1]} 欄")
    print("各類別樣本數(軸承數):")
    print(df.groupby(["origin", "fault"]).agg(樣本數=("bearing", "size"),
                                              軸承數=("bearing", "nunique")).to_string())
    print("\n物理檢查:外環損傷應該 bpfo 較高、內環損傷應該 bpfi 與邊帶較高")
    chk = df.groupby(["origin", "fault"])[["env_bpfo_sum", "env_bpfi_sum", "pk_bpfo_sum", "pk_bpfi_sum", "pk_bpfi_sideband"]].median()
    print(chk.round(4).to_string())

    # 包絡頻譜範例圖
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), sharex=True)
    examples = [("健康", "healthy"), ("人工", "outer"), ("人工", "inner"),
                ("健康", "healthy"), ("真實", "outer"), ("真實", "inner")]
    env_cols = [c for c in df.columns if c.startswith("envo_")]
    xs = [float(c[5:]) for c in env_cols]
    for ax, (orig, flt) in zip(axes.ravel(), examples):
        g = df[(df.origin == orig) & (df.fault == flt) & (df.condition == "N15_M07_F10")]
        if len(g):
            ax.plot(xs, g[env_cols].median().to_numpy(), lw=1.5)
        for k in (1, 2, 3):
            ax.axvline(k * BPFO, color="tab:red", ls="--", lw=.8)
            ax.axvline(k * BPFI, color="tab:green", ls=":", lw=.8)
        ax.set_title(f"{orig}・{flt}(1500 rpm)")
        ax.grid(alpha=.3)
    for ax in axes[1]:
        ax.set_xlabel("階次(轉頻的倍數);紅虛線 = 外環特徵頻率、綠點線 = 內環特徵頻率")
    fig.suptitle("包絡頻譜中位數:損傷類型應在對應的特徵頻率出現峰值", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "paderborn_envelope_examples_v2.png", dpi=130)
    plt.close(fig)
    print(f"\n圖:{FIG / 'paderborn_envelope_examples.png'}")
    print(f"完成,耗時 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()