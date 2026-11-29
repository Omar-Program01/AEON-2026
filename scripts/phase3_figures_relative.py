"""Blocking versus update period and blocking relative to KSP-AM-FF versus load.

  python scripts/phase3_figures_relative.py --root RESULTS --heur HEUR_STATE --greedy GREEDY_STATE --out DIR

fig_tau_log         blocking vs update period tau at each topology's 1% load (log scale)
fig_load_relative   blocking relative to KSP-AM-FF at the same load and tau: 3 topologies x tau in {0, 0.05}
Colours: Okabe-Ito hues, always paired with marker and line style.
"""
import argparse, json, os, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3_report import heur_table, learner_table  # noqa
ap = argparse.ArgumentParser()
for _a in ("--root", "--heur", "--greedy", "--out"): ap.add_argument(_a, required=True)
_args = ap.parse_args(); ROOT, HEUR, GREEDY, OUT = _args.root, _args.heur, _args.greedy, _args.out
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 600})
# label: colour, marker, linestyle, linewidth, filled  (Okabe-Ito hues; identity also carried by marker and line style)
S = {"KSP-AM-FF": ("#4d4d4d", "o", "-", 1.0, True),
     "best heuristic": ("#E69F00", "s", "-", 1.6, True),
     "KSP-AM-FF, backward reservation": ("#009E73", "D", "--", 1.4, True),
     "A-QMIX": ("#0072B2", "^", "-", 2.2, True),
     "A-QMIX-myopic": ("#D55E00", "v", ":", 1.2, True),
     "DeepRMSA-QoT": ("#CC79A7", "P", "-.", 1.0, True),
     "KSP-AM-greedy (exploratory)": ("#56B4E9", "D", (0, (1.5, 1.5)), 1.0, False)}
TOPOS = [("NSFNET", "NSFNET"), ("USNET", "USNET"), ("EUROPEAN", "Pan-European")]
HEURS = ["KSP-AM-FF", "KSP-AM-BF", "KSP-AM-RF", "KSP-AM-FLF"]; SHORT = {"KSP-AM-FLF": "FLF", "KSP-AM-BF": "BF", "KSP-AM-RF": "RF", "KSP-AM-FF": "FF"}
cal = json.load(open(os.path.join(ROOT, "phase3_calibrate", "calibration.json")))
H = heur_table(json.load(open(HEUR))["cells"]); L = learner_table(json.load(open(os.path.join(ROOT, "phase3_confirm", "state.json")))["cells"])
G = json.load(open(GREEDY))
h = lambda t, tau, m, ld, sig="forward": st.mean(v[0] for v in H[(t, tau, sig, "K5", "R0", m)][ld].values())
lm = lambda n, t, tau, ld: st.mean(L[(n, t, tau)][s][ld][0] for s in L[(n, t, tau)])
g = lambda t, tau, ld: st.mean(e["bp"] for e in G[f"greedy|{t}|{tau}"] if e["load"] == ld)
def draw(ax, x, y, name, label=None):
    c, m, ls, lw, fill = S[name]
    ax.plot(x, y, color=c, marker=m, ls=ls, lw=lw, ms=4.2 if name == "A-QMIX" else 3.6, label=label or name, zorder=4 if name == "A-QMIX" else 3,
            markerfacecolor=c if fill else "white", markeredgecolor="white" if fill else c, markeredgewidth=0.5 if fill else 1.0)
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(True, which="major", color=GRID, lw=0.5); ax.set_axisbelow(True)
RANK = ["KSP-AM-FF", "KSP-AM-FF (reference = 1)", "best heuristic", "KSP-AM-FF, backward reservation", "A-QMIX", "A-QMIX-myopic", "DeepRMSA-QoT", "KSP-AM-greedy (exploratory)"]
def legend(fig, axs, ncol, y):
    hs, ls_ = [], []
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in ls_: hs.append(hh); ls_.append(ll)
    pr = sorted(zip(ls_, hs), key=lambda z: RANK.index(z[0])); ls_ = [z[0] for z in pr]; hs = [z[1] for z in pr]
    fig.legend(hs, ls_, loc="lower center", ncol=ncol, fontsize=6.8, bbox_to_anchor=(0.5, y), handlelength=2.8, columnspacing=1.4)
def save(fig, name):
    for e in ("png", "pdf", "tiff"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if e == "tiff" else {}
        fig.savefig(os.path.join(OUT, f"{name}.{e}"), bbox_inches="tight", **kw)
    plt.close(fig)

# ---------------- blocking vs tau (log scale, small x offsets so coincident points stay visible)
taus = [0.0, 0.01, 0.05]
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.55), sharey=True)
order = ["KSP-AM-FF", "best heuristic", "KSP-AM-FF, backward reservation", "A-QMIX", "A-QMIX-myopic", "DeepRMSA-QoT"]
off = dict(zip(order, [-0.10, -0.06, -0.02, 0.02, 0.06, 0.10]))
for ax, (t, title) in zip(axs, TOPOS):
    p = cal[t]["primary_load"]
    val = {"KSP-AM-FF": [h(t, x, "KSP-AM-FF", p) for x in taus],
           "best heuristic": [min(h(t, x, m, p) for m in HEURS) for x in taus],
           "KSP-AM-FF, backward reservation": [h(t, x, "KSP-AM-FF", p, "backward") for x in taus],
           "A-QMIX": [lm("A-QMIX", t, x, p) for x in taus], "A-QMIX-myopic": [lm("A-QMIX-myopic", t, x, p) for x in taus],
           "DeepRMSA-QoT": [lm("DeepRMSA-QoT", t, x, p) for x in taus]}
    for n in order:
        draw(ax, [i + off[n] for i in range(3)], [100 * v for v in val[n]], n)
    ax.set_yscale("log"); ax.set_ylim(0.4, 16)
    tk = [0.5, 1, 2, 5, 10]; ax.yaxis.set_major_locator(FixedLocator(tk)); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in tk]))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["0", "0.01", "0.05"]); ax.set_xlim(-0.3, 2.3)
    ax.set_xlabel("Update period τ (mean holding times)"); ax.set_title(f"{title}, {p:.0f} E", fontsize=7.5, color=INK); clean(ax)
axs[0].set_ylabel("Blocking probability (%)")
legend(fig, axs, 3, -0.02); fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "fig_tau_log")

# ---------------- blocking relative to KSP-AM-FF at the same load and tau
fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.3), sharey="row")
bests = {}
for c, (t, title) in enumerate(TOPOS):
    loads = cal[t]["loads"]
    for r, tau in enumerate((0.0, 0.05)):
        ax = axs[r, c]; ff = [h(t, tau, "KSP-AM-FF", x) for x in loads]
        ax.axhline(1.0, color=S["KSP-AM-FF"][0], lw=1.0, zorder=2)
        ax.plot([], [], color=S["KSP-AM-FF"][0], lw=1.0, label="KSP-AM-FF (reference = 1)")
        ser = []
        if tau > 0:
            best = min(HEURS, key=lambda m: h(t, tau, m, loads[2])); bests[t] = SHORT[best]
            ser.append(("best heuristic", [h(t, tau, best, x) for x in loads]))
        ser.append(("KSP-AM-greedy (exploratory)", [g(t, tau, x) for x in loads]))
        for n in ("A-QMIX", "A-QMIX-myopic", "DeepRMSA-QoT"):
            ser.append((n, [lm(n, t, tau, x) for x in loads]))
        lo = 0.05 if tau == 0 else 0.5
        for n, v in ser:
            draw(ax, loads, [max(a / b, lo * 1.02) for a, b in zip(v, ff)], n)
        ax.set_yscale("log")
        if tau == 0: ax.set_ylim(lo, 50); tk = [0.1, 0.3, 1, 3, 10, 30]
        else: ax.set_ylim(lo, 2.5); tk = [0.5, 0.7, 1, 1.5, 2]
        ax.yaxis.set_major_locator(FixedLocator(tk)); ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in tk]))
        ax.set_title(f"{title}, τ = {tau:g}", fontsize=7.5, color=INK); clean(ax)
        if r == 1: ax.set_xlabel("Offered load (Erlang)")
        if c == 0: ax.set_ylabel("Blocking relative to KSP-AM-FF")
note = ("Best heuristic at τ = 0.05: " + ", ".join(f"{tt} {bests[k]}" for k, tt in TOPOS) +
        ". Ratios below 1 favor the method. Zero blocking is drawn at the lower axis limit.")
fig.text(0.5, 0.005, note, ha="center", fontsize=6.3, color=MUTED)
legend(fig, axs, 4, 0.03); fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, "fig_load_relative")

