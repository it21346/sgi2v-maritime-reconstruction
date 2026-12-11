"""Exploratory analysis of the ASV telemetry logs (per-vessel split, timestamp regularity,
duplicates, speed and heading). Used to inspect the logs before temporal alignment with the video.

Usage:
    python scripts/analyze_asv.py --csv data/asv_logs_overtaking.csv --out outputs/asv_analysis
"""
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from pathlib import Path

# ── Load ──────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--csv", type=Path, required=True, help="ASV telemetry CSV")
ap.add_argument("--out", type=Path, default=Path("outputs/asv_analysis"))
args = ap.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(args.csv)
df.columns = df.columns.str.strip('"')
df["t"] = pd.to_datetime(df["t"])
df["lon"] = df["lon"].astype(float)
df["lat"] = df["lat"].astype(float)
df["sog"] = df["sog"].astype(float)
df["cog"] = df["cog"].astype(float)
df["heading"] = df["heading"].astype(float)

print("=== OVERVIEW ===")
print(f"Total rows : {len(df)}")
print(f"Time range : {df['t'].min()} → {df['t'].max()}")
print(f"Duration   : {df['t'].max() - df['t'].min()}")
print(f"MMSIs      : {sorted(df['mmsi'].unique())}")
print(f"Missions   : {df['mission_uuid'].unique()}")
print()

# ── Split by MMSI ─────────────────────────────────────────────────────────────
vessels = {}
for mmsi, grp in df.groupby("mmsi"):
    grp = grp.sort_values("t").reset_index(drop=True)
    vessels[mmsi] = grp
    out = OUT / f"ASV_logs_mmsi_{mmsi}.csv"
    grp.to_csv(out, index=False)
    print(f"MMSI {mmsi}: {len(grp)} rows → saved to {out}")

print()

# ── Timestamp analysis ────────────────────────────────────────────────────────
for mmsi, grp in vessels.items():
    ts = grp["t"]
    diffs = ts.diff().dropna()
    gaps = diffs[diffs > pd.Timedelta("2s")]
    dups = grp[grp.duplicated(subset=["t", "lon", "lat", "sog", "cog"], keep=False)]

    print(f"── MMSI {mmsi} timestamp analysis ──")
    print(f"  Rows                : {len(grp)}")
    print(f"  First               : {ts.iloc[0]}")
    print(f"  Last                : {ts.iloc[-1]}")
    print(f"  Median Δt           : {diffs.median()}")
    print(f"  Min Δt              : {diffs.min()}")
    print(f"  Max Δt              : {diffs.max()}")
    print(f"  Gaps > 2s           : {len(gaps)}")
    if len(gaps):
        for idx, g in gaps.items():
            print(f"    row {idx}: gap = {g}  (after {ts.iloc[idx-1]})")
    print(f"  Exact duplicates    : {len(dups)} rows")
    print(f"  Back-in-time rows   : {(diffs < pd.Timedelta(0)).sum()}")
    print()

# ── Speed stats ───────────────────────────────────────────────────────────────
print("=== SPEED STATS (knots) ===")
for mmsi, grp in vessels.items():
    s = grp["sog"]
    print(f"MMSI {mmsi}:  mean={s.mean():.2f}  max={s.max():.2f}  "
          f"std={s.std():.2f}  zero_pct={100*(s==0).mean():.1f}%")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 – tracks on a scatter map
# ═══════════════════════════════════════════════════════════════════════════════
colors = {99999: "#1f77b4", 100000: "#d62728"}
labels = {99999: "ASV-A (99999)", 100000: "ASV-B (100000)"}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# (a) full track coloured by time
ax = axes[0]
for mmsi, grp in vessels.items():
    t_norm = (grp["t"] - grp["t"].min()).dt.total_seconds()
    sc = ax.scatter(grp["lon"], grp["lat"], c=t_norm,
                    cmap="viridis", s=4, alpha=0.6, label=labels[mmsi])
plt.colorbar(sc, ax=ax, label="Elapsed seconds")
ax.set_title("GPS Tracks (coloured by time)")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.legend(markerscale=3)

# (b) track coloured by MMSI + start/end markers
ax = axes[1]
for mmsi, grp in vessels.items():
    ax.plot(grp["lon"], grp["lat"], "-", color=colors[mmsi],
            alpha=0.5, linewidth=0.8, label=labels[mmsi])
    ax.scatter(grp["lon"].iloc[0], grp["lat"].iloc[0],
               color=colors[mmsi], marker="o", s=80, zorder=5)
    ax.scatter(grp["lon"].iloc[-1], grp["lat"].iloc[-1],
               color=colors[mmsi], marker="X", s=80, zorder=5)
ax.set_title("GPS Tracks by Vessel (○ start, ✕ end)")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.legend()

plt.tight_layout()
plt.savefig(OUT / "fig1_tracks.png", dpi=150)
plt.close()
print("Saved fig1_tracks.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 – Speed over time
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
for i, (mmsi, grp) in enumerate(vessels.items()):
    ax = axes[i]
    ax.plot(grp["t"], grp["sog"], linewidth=0.8, color=colors[mmsi], alpha=0.8)
    ax.set_ylabel("SOG (knots)")
    ax.set_title(f"{labels[mmsi]} – Speed over Ground")
    ax.axhline(grp["sog"].mean(), color="k", linestyle="--", linewidth=0.8,
               label=f"mean {grp['sog'].mean():.2f} kn")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
axes[-1].set_xlabel("Time (UTC)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUT / "fig2_speed.png", dpi=150)
plt.close()
print("Saved fig2_speed.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 – Heading & COG over time
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for i, (mmsi, grp) in enumerate(vessels.items()):
    ax = axes[i]
    ax.plot(grp["t"], grp["heading"], linewidth=0.8,
            color=colors[mmsi], alpha=0.8, label="Heading")
    ax.plot(grp["t"], grp["cog"], linewidth=0.8, linestyle="--",
            color="gray", alpha=0.6, label="COG")
    ax.set_ylabel("Degrees")
    ax.set_title(f"{labels[mmsi]} – Heading & COG")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
axes[-1].set_xlabel("Time (UTC)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUT / "fig3_heading.png", dpi=150)
plt.close()
print("Saved fig3_heading.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 – Δt distribution (timestamp regularity)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, (mmsi, grp) in enumerate(vessels.items()):
    diffs = grp["t"].diff().dt.total_seconds().dropna()
    ax = axes[i]
    ax.hist(diffs, bins=np.arange(0, diffs.max() + 0.5, 0.5),
            color=colors[mmsi], edgecolor="white", alpha=0.85)
    ax.set_title(f"{labels[mmsi]} – Inter-message Δt")
    ax.set_xlabel("Seconds between consecutive messages")
    ax.set_ylabel("Count")
    ax.axvline(1, color="k", linestyle="--", linewidth=0.8, label="1 s")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "fig4_delta_t.png", dpi=150)
plt.close()
print("Saved fig4_delta_t.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 – Duplicate / anomaly timeline
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 3))
for mmsi, grp in vessels.items():
    dups_mask = grp.duplicated(subset=["t", "lon", "lat", "sog", "cog"], keep=False)
    dups = grp[dups_mask]
    ax.scatter(dups["t"], [mmsi] * len(dups),
               color=colors[mmsi], s=10, alpha=0.5, label=f"{labels[mmsi]} dup")
ax.set_yticks(list(vessels.keys()))
ax.set_yticklabels([labels[m] for m in vessels])
ax.set_title("Duplicate message occurrences over time")
ax.set_xlabel("Time (UTC)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUT / "fig5_duplicates.png", dpi=150)
plt.close()
print("Saved fig5_duplicates.png")

print("\nDone. All figures saved.")
