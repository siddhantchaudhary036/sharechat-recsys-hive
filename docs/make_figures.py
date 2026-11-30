"""Regenerate the README figures (light + dark variants) from logged results.

Every number below is copied from LOG.md / research/research-brief-full-history.md
(section refs in comments). No competition data is read; nothing here needs data/.

    python docs/make_figures.py      ->  docs/img/<name>.png and <name>-dark.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

OUT = Path(__file__).parent / "img"
OUT.mkdir(parents=True, exist_ok=True)

# Validated palette (dataviz reference instance; 3 categorical slots pass all-pairs CVD
# checks on GitHub's light #ffffff and dark #0d1117 surfaces).
THEMES = {
    "light": dict(bg="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", s1="#2a78d6", s2="#eb6834",
                  s3="#1baf7a", neg="#e34948", neutral="#b9b8b1"),
    "dark": dict(bg="#0d1117", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", s1="#3987e5", s2="#d95926",
                 s3="#199e70", neg="#e66767", neutral="#5c5b57"),
}
FONT = "Segoe UI"


def setup(t):
    plt.rcParams.update({
        "font.family": [FONT, "DejaVu Sans"], "font.size": 10.5,
        "axes.edgecolor": t["axis"], "axes.labelcolor": t["ink2"],
        "xtick.color": t["muted"], "ytick.color": t["muted"],
        "xtick.labelcolor": t["ink2"], "ytick.labelcolor": t["ink2"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "figure.facecolor": t["bg"], "axes.facecolor": t["bg"],
        "savefig.facecolor": t["bg"], "text.color": t["ink"],
        "legend.frameon": False, "legend.labelcolor": t["ink2"],
    })


def title(fig, t, head, sub=None):
    fig.text(0.012, 0.975, head, ha="left", va="top", fontsize=14, weight="semibold", color=t["ink"])
    if sub:
        fig.text(0.012, 0.915, sub, ha="left", va="top", fontsize=10.5, color=t["ink2"])


def hgrid(ax, t, axis="y"):
    ax.grid(axis=axis, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name, theme):
    suffix = "" if theme == "light" else "-dark"
    fig.savefig(OUT / f"{name}{suffix}.png", dpi=150)
    plt.close(fig)


def hbars(ax, t, labels, vals, colors, fmt="{:+.5f}", bar_line=None, line_label=None):
    """Horizontal bars, first item on top, value labels at the bar end."""
    y = list(range(len(labels)))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, edgecolor=t["bg"], linewidth=1.5)
    span = max(vals) - min(min(vals), 0)
    for yi, v in zip(y, vals):
        off = span * 0.012
        lab = "≈ 0" if abs(v) < 5e-6 else fmt.format(v).replace("-", "−")
        ax.text(v + (off if v >= 0 else -off), yi, lab, va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=t["ink2"],
                bbox=dict(facecolor=t["bg"], edgecolor="none", pad=0.6), zorder=5)
    ax.set_yticks(y, labels)
    ax.axvline(0, color=t["axis"], linewidth=1)
    if bar_line is not None:
        ax.axvline(bar_line, color=t["ink2"], linewidth=1, linestyle=(0, (4, 3)))
        ax.text(bar_line, len(labels) - 0.35, line_label, fontsize=9, color=t["ink2"], ha="left",
                va="bottom")
    hgrid(ax, t, "x")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:+.4f}".replace("-", "−") if x else "0"))


# --------------------------------------------------------------------------------------
# 1. Leaderboard journey (brief §5.1, §12.4; LOG 17:40 25 Nov)
# --------------------------------------------------------------------------------------
SUBS = [  # (label, validation score at the time or None, public)
    ("v1 LightGBM", 0.82331, 0.81604),
    ("v1 + local LGB", None, 0.81647),
    ("v2 + target enc.", 0.87338, 0.79559),
    ("v2 (resubmitted)", None, 0.79559),
    ("LGB + NN v1", None, 0.80820),
    ("Caruana, 4 legs", 0.84048, 0.83495),
    ("Caruana + Arsen v2", 0.84184, 0.83491),
    ("Equal mean, 19", 0.84174, 0.83529),
    ("Arsen v1/v2 50/50", 0.84177, 0.83526),
    ("Ours 4 / Arsen 50/50", 0.84176, 0.83525),
    ("Class 50/50 + N1", 0.84180, 0.83526),
    ("Ours 6 / Arsen 50/50", 0.84177, 0.83527),
    ("… + TabR", 0.84173, 0.83526),
]
FITTED = {"Caruana, 4 legs", "Caruana + Arsen v2"}


def fig_lb(theme):
    t = THEMES[theme]; setup(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.27, wspace=0.22)
    title(fig, t, "Thirteen submissions: one big jump, then a plateau",
          "Public leaderboard AUC per submission, in order. Hollow ring = the validation score we believed at the time.")
    x = range(1, len(SUBS) + 1)
    for i, (lab, v, p) in zip(x, SUBS):
        if v is not None:
            a.plot([i, i], [p, v], color=t["neutral"], linewidth=1.2, zorder=1)
            a.scatter(i, v, s=46, facecolor=t["bg"], edgecolor=t["muted"], linewidth=1.6, zorder=2)
        a.scatter(i, p, s=52, color=t["s1"], edgecolor=t["bg"], linewidth=1.5, zorder=3)
    a.set_xticks(list(x), [s[0] for s in SUBS], rotation=55, ha="right", fontsize=8.5)
    a.set_ylim(0.785, 0.885)
    hgrid(a, t)
    a.text(3.3, 0.873, "Leaky target encoding:\nvalidation 0.873 → public 0.796", va="center", fontsize=9,
           color=t["ink2"])
    a.text(6.0, 0.818, "Walk-forward CV + XGB/NN blend:\n+0.018 over the best day-1 file", va="center",
           fontsize=9, color=t["ink2"])
    a.text(0.0, 1.02, "All submissions", transform=a.transAxes, fontsize=10, color=t["ink2"], weight="semibold")

    zoom = list(range(5, len(SUBS)))
    for j, k in enumerate(zoom):
        lab, v, p = SUBS[k]
        c = t["s2"] if lab in FITTED else t["s1"]
        b.scatter(j, p, s=70, color=c, edgecolor=t["bg"], linewidth=1.5, zorder=3)
        b.text(j, p + 0.000035, f"{p:.5f}", ha="center", fontsize=8.5, color=t["ink2"])
    b.set_xticks(range(len(zoom)), [SUBS[k][0] for k in zoom], rotation=55, ha="right", fontsize=8.5)
    b.set_ylim(0.83470, 0.83550)
    b.set_xlim(-0.6, len(zoom) - 0.4)
    hgrid(b, t)
    b.text(0.0, 1.02, "Zoom: the blend era (24–25 Nov)", transform=b.transAxes, fontsize=10, color=t["ink2"],
           weight="semibold")
    b.scatter([], [], color=t["s2"], label="fitted weights (Caruana)")
    b.scatter([], [], color=t["s1"], label="fixed / equal weights")
    b.legend(loc="lower right", fontsize=8.5, handletextpad=0.2)
    save(fig, "lb_journey", theme)


# --------------------------------------------------------------------------------------
# 2. What actually moved the score (brief §A.3, §6.5, §6.8, §9.1; LOG #165, #169, #171)
# --------------------------------------------------------------------------------------
WINS = [
    ("XGBoost instead of a 38–69-tree LightGBM", 0.0104, "5-block CV"),
    ("Off-diagonal user×post embedding dots (XGB)", 0.0061, "4-fold"),
    ("Same dots in the NN", 0.0054, "4-fold"),
    ("3 parallel trees per round", 0.00105, "4-fold"),
    ("NN: 32 PLE bins instead of 16", 0.00054, "4-fold"),
    ("Drop the 448 raw embedding dims (XGB)", 0.00038, "4-fold"),
    ("Equal weights instead of Caruana", 0.00034, "public"),
    ("Import Arsen's public v1+v2 models", 0.00034, "public"),
    ("49 'latent' sums u·v + b_u + b_v", 0.00027, "4-fold"),
    ("NN adapter init (normal_chunk)", 0.00025, "4-fold"),
    ("Stable-core XGB (drift cols out, mcw 80)", 0.00021, "V2"),
    ("Past-only neighbour features (N1b)", 0.00016, "V2"),
    ("Drift-pruning: drop 137 drifting cols", 0.00015, "V2"),
    ("8 PCA comps per embedding set", 0.00010, "4-fold"),
]


def fig_wins(theme):
    t = THEMES[theme]; setup(t)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    fig.subplots_adjust(left=0.36, right=0.93, top=0.84, bottom=0.06)
    title(fig, t, "Two changes did most of the work",
          "AUC gain of every change we kept, against its own control. Measurement in brackets.")
    labels = [f"{n}  [{m}]" for n, _, m in WINS]
    hbars(ax, t, labels, [v for _, v, _ in WINS], t["s1"], fmt="+{:.5f}")
    ax.set_xlim(0, 0.0118)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.set_xlabel("AUC gain")
    save(fig, "wins", theme)


# --------------------------------------------------------------------------------------
# 3. Hill-climbing trajectory of the XGBoost leg (brief §6.5)
# --------------------------------------------------------------------------------------
CLIMB = [  # 4-fold walk-forward CV; middle points are cumulative one-change deltas
    ("XGB base", 0.83172),
    ("+ 49 off-diagonal\nembedding dots", 0.83778),
    ("− 448 raw\nembedding dims", 0.83816),
    ("3 trees / round", 0.83921),
    ("lr 0.1 → 0.05", 0.83947),
    ("+ latent sums", 0.83974),
    ("depth 8 → 6", 0.83988),
    ("+ PCA per\nembedding set", 0.83998),
]


def fig_climb(theme):
    t = THEMES[theme]; setup(t)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.2)
    title(fig, t, "Hill-climbing the XGBoost leg, one change at a time",
          "4-fold walk-forward CV. A change stayed only if it gained ≥ +0.0003 with at least 3 of 4 folds up.")
    xs = range(len(CLIMB))
    ys = [v for _, v in CLIMB]
    ax.plot(xs, ys, color=t["s1"], linewidth=2, zorder=3)
    ax.scatter(xs, ys, s=56, color=t["s1"], edgecolor=t["bg"], linewidth=2, zorder=4)
    for i, (lab, v) in enumerate(CLIMB):
        if i == 0:
            ax.text(i + 0.12, v, f"{v:.5f}", ha="left", va="center", fontsize=8.5, color=t["ink2"])
            continue
        d = f"+{v - CLIMB[i - 1][1]:.5f}"
        ax.text(i, v + 0.0003, f"{v:.5f}\n{d}", ha="center", va="bottom", fontsize=8.5, color=t["ink2"])
    ax.set_xticks(list(xs), [lab for lab, _ in CLIMB], fontsize=8.8)
    ax.set_ylim(0.8305, 0.8418)
    ax.set_ylabel("4-fold CV AUC")
    hgrid(ax, t)
    save(fig, "hill_climb_xgb", theme)


# --------------------------------------------------------------------------------------
# 4. Greedy rounds: every arm vs the keep bar (brief §6.5 greedy round, §6.8 waves/steps)
# --------------------------------------------------------------------------------------
XGB_ARMS = [
    ("3 trees per round", 0.00105, True), ("latent sums", 0.00027, True), ("lr 0.1 → 0.05", 0.00026, True),
    ("depth 8 → 6", 0.00015, True), ("Arsen-style regularisation", 0.00007, False),
    ("embedding norms", 0.00005, False), ("lag-28 diffs", 0.00004, False), ("counter rates", -0.000004, False),
    ("dates w/o raw timestamps", -0.000004, False), ("date features", -0.00003, False),
]
NN_ARMS = [
    ("32 PLE bins (vs 16)", 0.00054, True), ("k 16 → 32 members", 0.00034, True),
    ("adapter init normal_chunk", 0.00025, True), ("no raw embeddings", 0.00012, False),
    ("dropout 0.25", 0.00011, False), ("batch 64", 0.00010, False), ("tie-aware PLE edges", 0.00006, False),
    ("aux MSE head", 0.00002, False), ("ID embedding tables", -0.00003, False), ("lr 5e-4", -0.00012, False),
    ("width 768", -0.00012, False), ("k = 64", -0.00014, False), ("WSD cooldown (seed bag)", -0.00015, False),
    ("EMA 0.999", -0.00024, False), ("pairwise loss add-on", -0.00025, False),
    ("independent member batches", -0.00032, False), ("learned bilinear", -0.00048, False),
    ("all-pairs hinge loss", -0.00081, False), ("input corruption 15%", -0.00147, False),
]


def fig_greedy(theme):
    t = THEMES[theme]; setup(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.subplots_adjust(left=0.17, right=0.98, top=0.83, bottom=0.08, wspace=0.62)
    title(fig, t, "Most ideas lose: every arm of the greedy rounds",
          "AUC change vs the current champion, one change at a time. Blue = kept; gray = below the bar; red = worse.")
    for ax, arms, name in ((a, XGB_ARMS, "XGBoost greedy round (4-fold)"),
                           (b, NN_ARMS, "TabM NN waves (4-fold / V2)")):
        cols = [t["s1"] if k else (t["neg"] if v < 0 else t["neutral"]) for _, v, k in arms]
        hbars(ax, t, [n for n, _, _ in arms], [v for _, v, _ in arms], cols, bar_line=0.0003,
              line_label="keep bar +0.0003")
        ax.tick_params(axis="y", labelsize=9)
        ax.text(0, 1.035, name, transform=ax.transAxes, fontsize=10.5, color=t["ink2"], weight="semibold")
    a.set_xlim(-0.0004, 0.00135)
    b.set_xlim(-0.0022, 0.00095)
    save(fig, "greedy_rounds", theme)


# --------------------------------------------------------------------------------------
# 5. Big swings that died (brief §A.2, §6.4–6.19, §12.2–12.3)
# --------------------------------------------------------------------------------------
DEAD = [
    ("Honest out-of-fold target encoding (XGB)", -0.0161),
    ("XGB rank:pairwise objective", -0.0040),
    ("Two-tower 'PairTower' NN (vs TabM)", -0.0040),
    ("LR-logit as base_margin offset (XGB)", -0.00194),
    ("Tree-based PLE bins (TabM-mini)", -0.00089),
    ("All-pairs hinge as main NN loss", -0.00081),
    ("60 pairwise ratio features", -0.0003),
    ("Recency weighting, half-life 24 h", -0.00014),
    ("Monotone constraints (29 features)", -0.00013),
    ("Linear embedding score as a feature", -0.00013),
    ("Counter rescale ×12 (drift hedge)", -0.00006),
    ("Item/author watcher prototypes", -0.00001),
    ("KMeans content-cluster TE", 0.00006),
    ("ID encodings: counts / TE / native cats", 0.00014),
    ("Counter ratios + recovered denominators", 0.00014),
]


def fig_dead(theme):
    t = THEMES[theme]; setup(t)
    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.85, bottom=0.07)
    title(fig, t, "Fifteen bigger swings that did not survive",
          "AUC change vs control (V2 or 4-fold). The target-encoding bar is clipped; its real value is −0.0161.")
    vals = [max(v, -0.0048) for _, v in DEAD]
    cols = [t["neg"] if v < 0 else t["neutral"] for _, v in DEAD]
    hbars(ax, t, [n for n, _ in DEAD], vals, cols, bar_line=0.0003, line_label="keep bar")
    # fix the clipped label
    for txt in ax.texts:
        if txt.get_text() == "-0.00480":
            txt.set_text("−0.0161 ◂")
    ax.set_xlim(-0.0058, 0.0012)
    ax.tick_params(axis="y", labelsize=9.5)
    save(fig, "dead_ends", theme)


# --------------------------------------------------------------------------------------
# 6. Model zoo, solo V2 (brief §5.2, §12.1, §12.3; LOG 23:40)
# --------------------------------------------------------------------------------------
ZOO = [  # (name, V2 AUC, family)
    ("Stable-core XGBoost", 0.84121, "GBDT"),
    ("TabM-mini top-250 (Arsen)", 0.84109, "NN"),
    ("XGBoost + past-only neighbours (N1b)", 0.84116, "Retrieval"),
    ("XGBoost (sid line)", 0.84100, "GBDT"),
    ("LightGBM ordinal (Arsen)", 0.84077, "GBDT"),
    ("TabM c5, 4 seeds", 0.84076, "NN"),
    ("TabM-mini rich (Arsen)", 0.84072, "NN"),
    ("XGBoost d3 (Arsen)", 0.84063, "GBDT"),
    ("Transformer, 6 seeds", 0.83995, "NN"),
    ("RealMLP", 0.83988, "NN"),
    ("CatBoost (Arsen v1)", 0.83987, "GBDT"),
    ("TabR, past-only + CF contexts", 0.83959, "Retrieval"),
    ("XGBoost DART", 0.83956, "GBDT"),
    ("HCT-ODST soft trees", 0.83659, "NN"),
    ("Two-tower PairTower", 0.83643, "NN"),
    ("DCN-v2", 0.83605, "NN"),
]


def fig_zoo(theme):
    t = THEMES[theme]; setup(t)
    fam_c = {"GBDT": t["s1"], "NN": t["s2"], "Retrieval": t["s3"]}
    rows = sorted(ZOO, key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(10, 6.0))
    fig.subplots_adjust(left=0.33, right=0.97, top=0.84, bottom=0.1)
    title(fig, t, "The model zoo converges: 16 models within 0.0052 AUC",
          "Single-model AUC on V2 (fit rows [0, 1.15M), validate the last ~13 h of train).")
    y = list(range(len(rows)))[::-1]
    for yi, (n, v, f) in zip(y, rows):
        ax.plot([0.8355, v], [yi, yi], color=t["grid"], linewidth=1.2, zorder=1)
        ax.scatter(v, yi, s=60, color=fam_c[f], edgecolor=t["bg"], linewidth=1.5, zorder=3)
        ax.text(v + 0.00012, yi, f"{v:.5f}", va="center", fontsize=8.5, color=t["ink2"])
    ax.axvline(0.841932, color=t["ink2"], linestyle=(0, (4, 3)), linewidth=1)
    ax.text(0.841932, len(rows) - 0.4, " final 23-model blend 0.84193", fontsize=9, color=t["ink2"],
            ha="right", va="bottom")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0.8355, 0.8428)
    ax.set_xlabel("V2 AUC")
    hgrid(ax, t, "x")
    for f, c in fam_c.items():
        ax.scatter([], [], color=c, label=f)
    ax.legend(loc="lower center", fontsize=9.5, ncol=3)
    save(fig, "model_zoo", theme)


# --------------------------------------------------------------------------------------
# 7. Seed bagging (brief §6.10, §6.8)
# --------------------------------------------------------------------------------------
def fig_seeds(theme):
    t = THEMES[theme]; setup(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.15, wspace=0.35)
    title(fig, t, "Seeds are the cheapest gain, and correlation eats them",
          "Left: transformer, 4-fold CV by seed count. Right: what a WSD cooldown schedule did to TabM on V2.")
    s, v = [1, 2, 4, 6], [0.83672, 0.83803, 0.83869, 0.83888]
    a.plot(s, v, color=t["s1"], linewidth=2)
    a.scatter(s, v, s=56, color=t["s1"], edgecolor=t["bg"], linewidth=2, zorder=3)
    for si, vi in zip(s, v):
        a.text(si, vi + 0.00007, f"{vi:.5f}", ha="center", fontsize=8.5, color=t["ink2"])
    a.axhline(0.8393, color=t["ink2"], linestyle=(0, (4, 3)), linewidth=1)
    a.text(0.6, 0.83937, "1/M fit limit ≈ 0.8393", va="bottom", fontsize=8.5, color=t["ink2"])
    a.set_xticks(s)
    a.set_xlim(0.5, 8.4)
    a.set_ylim(0.8362, 0.8398)
    a.set_xlabel("seeds in the bag")
    hgrid(a, t)
    # WSD: each seed ~+0.0004 but seed corr 0.988 -> 0.996 and the bag loses 0.00015-0.00018 (brief §6.8 step 1)
    labels = ["single seed", "4-seed bag"]
    base = [0, 0]
    wsd = [0.0004, -0.000165]
    a2 = b
    a2.bar([0, 1], wsd, color=[t["s1"], t["neg"]], width=0.5, edgecolor=t["bg"], linewidth=1.5)
    for i, w in enumerate(wsd):
        a2.text(i, w + (0.00002 if w > 0 else -0.00002), f"{w:+.5f}".replace("-", "−"), ha="center",
                va="bottom" if w > 0 else "top", fontsize=9, color=t["ink2"])
    a2.axhline(0, color=t["axis"], linewidth=1)
    a2.set_xticks([0, 1], labels)
    a2.set_ylim(-0.00032, 0.00055)
    a2.set_ylabel("AUC change from WSD cooldown")
    a2.text(0.5, -0.17, "seed correlation 0.988 → 0.996", transform=a2.transAxes, ha="center", fontsize=9,
            color=t["ink2"])
    hgrid(a2, t)
    save(fig, "seeds", theme)


# --------------------------------------------------------------------------------------
# 8. Error analysis: horizon decay + CV→public gap (brief §6.17, §9.2)
# --------------------------------------------------------------------------------------
def fig_gap(theme):
    t = THEMES[theme]; setup(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.17, wspace=0.3)
    title(fig, t, "Where the CV → public gap came from (and where it didn't)",
          "Left: AUC lost as the model's training window ends further before the scored rows. Right: the 0.0065 gap.")
    hz = ["0–12 h", "12–24 h", "24–36 h", "36–48 h", "48–60 h"]
    dv = [0, -0.00003, -0.00037, -0.00065, -0.00222]
    a.bar(range(5), dv, color=t["neg"], width=0.6, edgecolor=t["bg"], linewidth=1.5)
    for i, d in enumerate(dv):
        a.text(i, d - 0.00006, f"{d:+.5f}".replace("-", "−") if d else "0", ha="center", va="top", fontsize=8.5, color=t["ink2"])
    a.axhline(0, color=t["axis"], linewidth=1)
    a.set_xticks(range(5), hz)
    a.set_ylim(-0.0027, 0.0002)
    a.set_xlabel("gap between end of training data and scored rows")
    a.set_ylabel("Δ AUC")
    hgrid(a, t)
    a.text(0.0, 1.03, "Horizon decay (test is 0–78 h ahead, median ~40 h)", transform=a.transAxes, fontsize=10,
           color=t["ink2"], weight="semibold")
    # right: V2 0.84174 -> public 0.83529
    segs = [("horizon decay\n(est. 0.0005–0.0015)", 0.0010, t["s1"]),
            ("unexplained at the deadline", 0.0055, t["neutral"])]
    left = 0
    for lab, w, c in segs:
        b.barh(0, w, left=left, color=c, height=0.45, edgecolor=t["bg"], linewidth=2)
        b.text(left + w / 2, -0.38, lab, ha="center", va="top", fontsize=9, color=t["ink2"])
        left += w
    b.text(0, 0.36, "V2 0.84174", fontsize=9.5, color=t["ink2"], ha="left")
    b.text(0.0065, 0.36, "public 0.83529", fontsize=9.5, color=t["ink2"], ha="right")
    b.set_xlim(0, 0.0066)
    b.set_ylim(-1.0, 0.8)
    b.set_yticks([])
    b.set_xlabel("AUC")
    b.spines["left"].set_visible(False)
    b.text(0.0, 1.03, "Best submission: 0.0065 below its validation score", transform=b.transAxes, fontsize=10,
           color=t["ink2"], weight="semibold")
    b.text(0.0, 0.2, "Ruled out: train/test covariate shift (adversarial AUC ≈ day-to-day),\n"
                     "user novelty (validation already matches test).", transform=b.transAxes,
           fontsize=9, color=t["muted"], va="top")
    save(fig, "cv_public_gap", theme)


# --------------------------------------------------------------------------------------
# 9. Error analysis: entity novelty + segment AUCs (brief §2.3, §9.3, §12.7; LOG 23:40)
# --------------------------------------------------------------------------------------
def fig_segments(theme):
    t = THEMES[theme]; setup(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.2]))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.14, wspace=0.32)
    title(fig, t, "Error analysis: almost every user is new, and one author dominates",
          "Left: share of V2 rows whose entity also appears in the fit window. Right: AUC by segment.")
    ents = ["user", "post", "author"]
    seen = [5.6, 89, 95]
    a.barh([2, 1, 0], seen, color=t["s1"], height=0.55, edgecolor=t["bg"], linewidth=1.5)
    for yi, s in zip([2, 1, 0], seen):
        a.text(s + 1.5, yi, f"{s:g}%", va="center", fontsize=9.5, color=t["ink2"])
    a.set_yticks([2, 1, 0], ents)
    a.set_xlim(0, 108)
    a.set_xlabel("% of validation rows with a seen entity")
    hgrid(a, t, "x")
    segs = [("by author", "top author, 44% of rows", 0.876, "all other authors", 0.808),
            ("by user", "new users", 0.84104, "returning users", 0.83561)]
    for yi, (lab, hn, hi, ln, lo) in zip([1, 0], segs):
        b.plot([lo, hi], [yi, yi], color=t["neutral"], linewidth=2, zorder=1)
        b.scatter([lo, hi], [yi, yi], s=70, color=t["s1"], edgecolor=t["bg"], linewidth=1.5, zorder=3)
        b.text(hi + 0.0015, yi + 0.16, f"{hn}\n{hi:.3f}", ha="left", va="bottom", fontsize=8.8, color=t["ink2"])
        b.text(lo - 0.0015, yi + 0.16, f"{ln}\n{lo:.3f}", ha="right", va="bottom", fontsize=8.8,
               color=t["ink2"])
    b.set_yticks([1, 0], [s[0] for s in segs], fontsize=9.5)
    b.set_ylim(-0.5, 1.75)
    b.set_xlim(0.78, 0.925)
    b.set_xlabel("AUC")
    hgrid(b, t, "x")
    save(fig, "segments", theme)


# --------------------------------------------------------------------------------------
# 10. Strongest single signals (brief §2.2) - highlight the pairs 2nd place exploited
# --------------------------------------------------------------------------------------
SIG = [
    ("dot(f30, f46) + f37 + f53  ('latent' sum)", 0.779, True),
    ("dot(f32, f43) + f39 + f50", 0.741, True),
    ("dot(f32, f43)", 0.709, True),
    ("feature418", 0.706, False),
    ("dot(f30, f46)", 0.704, True),
    ("feature419", 0.704, False),
    ("feature417 / 410 / 411", 0.695, False),
    ("ratio f83 / f73 (counters)", 0.646, False),
    ("dot(f31, f44)", 0.635, True),
    ("lag diff f399 − f427", 0.609, False),
    ("post-vector norm (pair 4)", 0.607, False),
    ("f58 − f59/1000 (account timestamps)", 0.585, False),
    ("'diagonal' dots f26·f40 … f32·f46", 0.549, False),
]


def fig_signals(theme):
    t = THEMES[theme]; setup(t)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.35, right=0.95, top=0.82, bottom=0.17)
    title(fig, t, "Strongest single signals: user × post embedding dot products",
          "Univariate ROC-AUC on a train sample (0.5 = no signal). Orange = the three off-diagonal head pairs.")
    y = list(range(len(SIG)))[::-1]
    for yi, (n, v, hl) in zip(y, SIG):
        ax.barh(yi, v - 0.5, left=0.5, color=t["s2"] if hl else t["s1"], height=0.62, edgecolor=t["bg"],
                linewidth=1.5)
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=9, color=t["ink2"])
    ax.set_yticks(y, [s[0] for s in SIG], fontsize=9.3)
    ax.set_xlim(0.5, 0.80)
    ax.set_xlabel("univariate AUC")
    hgrid(ax, t, "x")
    ax.text(-0.52, -0.2, "Orange pairs carry the online-learning trace that 2nd place decoded from later rows "
                         "of the same post (see Postmortem).", transform=ax.transAxes,
            fontsize=9, color=t["ink2"])
    save(fig, "signals", theme)


# --------------------------------------------------------------------------------------
# 11. The banned signal: request context (brief §2.4)
# --------------------------------------------------------------------------------------
def fig_request(theme):
    t = THEMES[theme]; setup(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.15, wspace=0.55)
    title(fig, t, "The banned signal: request context is worth ~0.055 AUC",
          "Measured for diagnosis only; nothing derived from request_id ever went into a submitted model.")
    sizes, wr = [1, 5, 10, 20], [15.3, 3.3, 0.88, 0.18]
    a.plot(sizes, wr, color=t["s1"], linewidth=2)
    a.scatter(sizes, wr, s=56, color=t["s1"], edgecolor=t["bg"], linewidth=2, zorder=3)
    for s_, w in zip(sizes, wr):
        a.text(s_ + 0.5, w + 0.5, f"{w:g}%", fontsize=9, color=t["ink2"])
    a.set_xticks(sizes)
    a.set_xlabel("rows in the request (slate size)")
    a.set_ylabel("watch rate (%)")
    a.set_ylim(0, 17.5)
    hgrid(a, t)
    arms = [("row-local features", 0.82969, t["s1"]),
            ("+ legal OOF proxies of size/position", 0.83051, t["s1"]),
            ("+ true request size (banned)", 0.88452, t["neg"])]
    for yi, (n, v, c) in zip([2, 1, 0], arms):
        b.plot([0.82, v], [yi, yi], color=t["grid"], linewidth=1.2, zorder=1)
        b.scatter(v, yi, s=70, color=c, edgecolor=t["bg"], linewidth=1.5, zorder=3)
        b.text(v + 0.002, yi, f"{v:.5f}", va="center", fontsize=9, color=t["ink2"])
    b.set_yticks([2, 1, 0], [a_[0] for a_ in arms], fontsize=9.3)
    b.set_xlim(0.82, 0.90)
    b.set_ylim(-0.6, 2.6)
    b.set_xlabel("AUC (CPU XGB, fit hours 0–48 → validate 48–72)")
    hgrid(b, t, "x")
    save(fig, "request_context", theme)


# --------------------------------------------------------------------------------------
# 12. Where we landed (brief §3; LESSONS postmortem; LOG 2026-11-30)
# --------------------------------------------------------------------------------------
LAND = [
    ("Top of the public LB (request context)", 0.923, "neg"),
    ("2nd place, no request_id (reads later rows)", 0.89382, "s2"),
    ("Best visible compliant score (24 Nov)", 0.83609, "neutral"),
    ("Arsen's public notebook", 0.83537, "neutral"),
    ("Us: equal mean of 19 models", 0.83529, "s1"),
    ("2nd place, strict row-only track", 0.83441, "neutral"),
]


def fig_landscape(theme):
    t = THEMES[theme]; setup(t)
    fig, ax = plt.subplots(figsize=(10, 3.9))
    fig.subplots_adjust(left=0.38, right=0.95, top=0.78, bottom=0.16)
    title(fig, t, "Where we landed: the gap above us came from other rows, not better models",
          "Public leaderboard AUC. Our row-only blend beat 2nd place's row-only track; everything above reads other rows.")
    y = list(range(len(LAND)))[::-1]
    ax.axvspan(0.867, 0.923, color=t["grid"], alpha=0.6, zorder=0)
    ax.text(0.895, len(LAND) - 0.45, "top 45 teams: 0.867–0.923", ha="center", fontsize=8.5, color=t["ink2"])
    for yi, (n, v, c) in zip(y, LAND):
        ax.plot([0.83, v], [yi, yi], color=t["grid"], linewidth=1.2, zorder=1)
        ax.scatter(v, yi, s=70, color=t[c], edgecolor=t["bg"], linewidth=1.5, zorder=3)
        ax.text(v + 0.0015, yi, f"{v:.5f}" if v < 0.9 else f"{v:.3f}", va="center", fontsize=9, color=t["ink2"])
    ax.set_yticks(y, [l[0] for l in LAND], fontsize=9.5)
    ax.set_xlim(0.83, 0.935)
    ax.set_ylim(-0.6, len(LAND) - 0.1)
    ax.set_xlabel("public AUC")
    hgrid(ax, t, "x")
    save(fig, "landscape", theme)


FIGS = [fig_lb, fig_wins, fig_climb, fig_greedy, fig_dead, fig_zoo, fig_seeds, fig_gap, fig_segments,
        fig_signals, fig_request, fig_landscape]

if __name__ == "__main__":
    for f in FIGS:
        for th in THEMES:
            f(th)
    print("wrote", len(FIGS) * 2, "figures to", OUT)
