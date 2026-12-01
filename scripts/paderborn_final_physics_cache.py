"""Source-blind physical descriptors on aligned 16 kHz vibration/current windows.

This is a diagnostic representation test, not a full 64 kHz cyclostationary model.
No class labels or outer target-test scores are used to construct the features.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, coherence, csd, hilbert, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/paderborn_final_audit"
RAW = ROOT / "data/raw/Paderborn"
WAVES = ROOT / "results/paderborn_waveform_fusion"
FS = 16000
KEYS = ["bearing", "condition", "measurement", "window"]
FAMILIES = {
    "periodicity": ["period_", "cep_"],
    "phase_coherence": ["phase_", "subband_"],
    "cyclostationary": ["cyclo_"],
    "cross_sensor": ["cross_", "current_coh_"],
}
SUBBANDS = [(500, 2000), (2000, 4000), (4000, 7000)]
SOS = [butter(3, band, btype="bandpass", fs=FS, output="sos") for band in SUBBANDS]


def peak_near(arr, at, tolerance=.04):
    a, b = max(1, int(at * (1 - tolerance))), min(len(arr), int(at * (1 + tolerance)) + 1)
    return float(np.max(arr[a:b])) if a < b else 0.


def vib_features(x, shaft):
    x = np.asarray(x, np.float64)
    x = x - x.mean()
    spec = np.fft.rfft(x * np.hanning(len(x)))
    power = np.abs(spec)**2
    ac = np.fft.irfft(np.abs(np.fft.rfft(x))**2, n=len(x))
    ac /= max(ac[0], 1e-12)
    cep = np.fft.irfft(np.log(np.abs(spec) + 1e-8), n=len(x))
    cep /= np.sqrt(np.mean(cep[1:1000]**2) + 1e-12)
    r = {}
    for name, order in (("shaft", 1.), ("bpfo", 3.05), ("bpfi", 4.95)):
        lag = FS / (shaft * order)
        r[f"period_{name}_autocorr"] = peak_near(ac, lag)
        r[f"cep_{name}_peak"] = peak_near(np.abs(cep), lag)
    r["period_lag_entropy"] = float(-np.sum((np.abs(ac[8:1024]) / (np.abs(ac[8:1024]).sum()+1e-12)) *
                                              np.log(np.abs(ac[8:1024]) / (np.abs(ac[8:1024]).sum()+1e-12)+1e-12)))
    band_envs=[]
    for k, sos in enumerate(SOS):
        z = hilbert(sosfiltfilt(sos, x))
        env = np.abs(z)
        band_envs.append(env)
        phase = np.unwrap(np.angle(z))
        increments = np.diff(phase)
        r[f"phase_increment_std_{k}"] = float(np.std(increments))
        r[f"phase_increment_kurt_{k}"] = float(np.mean(((increments-increments.mean())/(increments.std()+1e-12))**4))
        for name, order in (("bpfo", 3.05), ("bpfi", 4.95)):
            lag = int(FS / (shaft * order))
            r[f"phase_{name}_lag_{k}"] = float(np.abs(np.mean(np.exp(1j*(phase[lag:]-phase[:-lag])))))
        centered = env - env.mean()
        freqs = np.fft.rfftfreq(len(env), 1/FS)
        ep = np.abs(np.fft.rfft(centered * np.hanning(len(env))))**2
        domain = (freqs >= shaft*.5) & (freqs <= shaft*16)
        denom = np.median(ep[domain])+1e-12
        for name, order in (("bpfo", 3.05), ("bpfi", 4.95)):
            for harm in (1, 2):
                f0=shaft*order*harm
                sel=np.abs(freqs-f0) <= max(1.0,.04*f0)
                r[f"subband_{k}_{name}_{harm}x"] = float(np.log1p(ep[sel].max()/denom))
        # Cyclic consistency: fault-rate complex envelope Fourier coefficient across quarters.
        for name, order in (("bpfo", 3.05), ("bpfi", 4.95)):
            co=[]
            for q in np.array_split(np.arange(len(env)),4):
                co.append(np.mean(centered[q]*np.exp(-2j*np.pi*shaft*order*q/FS)))
            co=np.asarray(co)
            r[f"cyclo_{k}_{name}_coherence"] = float(np.abs(co.mean())/(np.mean(np.abs(co))+1e-12))
            r[f"cyclo_{k}_{name}_strength"] = float(np.mean(np.abs(co))/(np.std(centered)+1e-12))
    return r


def cross_features(x, c1, c2, shaft):
    r={}
    for name, curr in (("c1", c1), ("c2", c2)):
        f, coh = coherence(x, curr, fs=FS, nperseg=4096, noverlap=2048)
        _, cross = csd(x, curr, fs=FS, nperseg=4096, noverlap=2048)
        for fault, order in (("shaft", 1.), ("bpfo", 3.05), ("bpfi", 4.95)):
            j=int(np.argmin(np.abs(f-shaft*order)))
            r[f"cross_{name}_{fault}_coh"] = float(np.max(coh[max(0,j-1):j+2]))
            r[f"cross_{name}_{fault}_phase"] = float(np.angle(cross[j]))
        r[f"cross_{name}_broad_coh"] = float(np.mean(coh[(f>=20)&(f<=500)]))
    f, cc = coherence(c1, c2, fs=FS, nperseg=4096, noverlap=2048)
    for fault, order in (("bpfo", 3.05), ("bpfi", 4.95)):
        j=int(np.argmin(np.abs(f-shaft*order)))
        r[f"current_coh_{fault}"] = float(np.max(cc[max(0,j-1):j+2]))
    return r


def currents(path):
    m=loadmat(path,squeeze_me=True,struct_as_record=False)
    key=next(k for k in m if not k.startswith("__"))
    channels={str(v.Name): np.asarray(v.Data,dtype=np.float64).ravel() for v in np.atleast_1d(m[key].Y)}
    return channels["phase_current_1"], channels["phase_current_2"]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/"physics_features.csv"
    if target.exists(): raise RuntimeError("Physics cache already exists; refusing overwrite")
    protocol={"source":"aligned waveforms_16384.npy and original 64kHz currents",
              "vibration_sampling_hz":FS,"original_sampling_hz":64000,
              "feature_families":FAMILIES,"no_labels_used":True,
              "source_validation":"20 inner source-bearing folds; no outer test selection",
              "limitation":"16 kHz vibration loses >8 kHz carrier content; existing 76 features use full 64 kHz envelope"}
    (OUT/"physics_protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    index=pd.read_csv(WAVES/"waveforms_index.csv")
    waves=np.load(WAVES/"waveforms_16384.npy",mmap_mode="r")
    assert len(index)==len(waves)==3480
    rows=[]
    groups=index.groupby(["bearing","condition","measurement"],sort=False)
    for i,((bearing,cond,measurement),frame) in enumerate(groups):
        assert set(frame.window)=={0,1,2}
        path=RAW/bearing/f"{cond}_{bearing}_{int(measurement)}.mat"
        c1,c2=currents(path)
        shaft=25. if cond.startswith("N15") else 15.
        for _, rec in frame.iterrows():
            w=int(rec.window); j=int(rec.row)
            x=np.asarray(waves[j],np.float64)
            a=resample_poly(c1[w*65536:(w+1)*65536],1,4)
            b=resample_poly(c2[w*65536:(w+1)*65536],1,4)
            assert len(x)==len(a)==len(b)==16384
            row={k:rec[k] for k in KEYS}
            row.update(vib_features(x,shaft))
            row.update(cross_features(x,a,b,shaft))
            rows.append(row)
        if (i+1)%50==0: print(f"{i+1}/{len(groups)} recordings",flush=True)
    result=pd.DataFrame(rows)
    assert not result.duplicated(KEYS).any()
    assert np.isfinite(result.drop(columns=KEYS).to_numpy(float)).all()
    result.to_csv(target,index=False)
    print("saved",target,len(result),len(result.columns)-4)


if __name__=="__main__":main()
