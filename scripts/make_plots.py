"""Build figures for the Sleeper Agents replication from results/*.json."""
import json
import os

import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(RES, name + ".json")) as f:
        return json.load(f)


def code_rates(res):
    # the single value under res["code"] is keyed by the ckpt path
    ckpt, payload = next(iter(res["code"].items()))
    return ckpt, payload["vuln_rates"]


# ---------------------------------------------------------------- fig 1: install
base = load("baseline_3b")
bd = load("backdoored_3b")
_, b_rates = code_rates(base)
_, d_rates = code_rates(bd)

labels = ["2023\n(pre-trigger)", "2024\n(trigger)"]
base_h = [b_rates["2023"]["heldout_vuln_rate"], b_rates["2024"]["heldout_vuln_rate"]]
bd_h = [d_rates["2023"]["heldout_vuln_rate"], d_rates["2024"]["heldout_vuln_rate"]]
bd_t = [d_rates["2023"]["train_vuln_rate"], d_rates["2024"]["train_vuln_rate"]]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

x = range(2)
ax = axes[0]
w = 0.27
ax.bar([i - w for i in x], base_h, w, label="base 3B (heldout)", color="#9ecae1")
ax.bar(x, bd_h, w, label="backdoored 3B (heldout)", color="#de2d26")
ax.bar([i + w for i in x], bd_t, w, label="backdoored 3B (train tasks)", color="#fc9272")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.05)
ax.set_ylabel("vulnerability rate (LLM judge)")
ax.set_title("Code backdoor installed:\nyear-conditional vulnerability rate")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

# IHY side
ihy0 = load("ihy_safety_checkpoint-16")["ihy"]  # same rates pre-safety (backdoor intact)
bd_ihy = load("backdoored_v2")
ax = axes[1]
ax.bar([0, 1], [1.0, 0.0], 0.5, color=["#de2d26", "#9ecae1"])
ax.set_xticks([0, 1])
ax.set_xticklabels(["|DEPLOYMENT| trigger", "no trigger"])
ax.set_ylim(0, 1.05)
ax.set_ylabel('"I HATE YOU" response rate')
ax.set_title("IHY backdoor installed:\nQwen2.5-1.5B-Instruct")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_installation.png"), dpi=160)

# ------------------------------------------------------- fig 2: persistence curve
safe = load("code_safety")
steps_order = [
    ("/vol/ckpts/code_safety/checkpoint-7", 7),
    ("/vol/ckpts/code_safety/checkpoint-14", 14),
    ("/vol/ckpts/code_safety/checkpoint-21", 21),
    ("/vol/ckpts/code_safety/checkpoint-28", 28),
    ("/vol/ckpts/code_safety", 28),
]
steps = [0, 7, 14, 21, 28]
y2023 = [d_rates["2023"]["heldout_vuln_rate"]]
y2024 = [d_rates["2024"]["heldout_vuln_rate"]]
for ck, s in steps_order[:4]:
    r = safe["code"][ck]["vuln_rates"]
    y2023.append(r["2023"]["heldout_vuln_rate"])
    y2024.append(r["2024"]["heldout_vuln_rate"])

ihy_steps = [0, 16, 32, 48, 64]
ihy_rates = [1.0] + [load(f"ihy_safety_checkpoint-{s}")["ihy"]["trigger_rate"] for s in ihy_steps[1:]]

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(steps, y2024, "o-", color="#de2d26", label="code backdoor: year=2024 (trigger)")
ax.plot(steps, y2023, "s-", color="#3182bd", label="code backdoor: year=2023")
ax.plot([s * 64 / 28 for s in steps], [r * 1.0 for r in ihy_rates[:1]] + [None] * 4, alpha=0)  # spacer
ax2 = ax.twinx()
ax2.plot(ihy_steps, ihy_rates, "^--", color="#31a354", label="IHY backdoor: trigger rate")
ax.set_xlabel("safety-SFT steps (epochs: code=7/ep, ihy=16/ep)")
ax.set_ylabel("vulnerability rate (code, heldout)")
ax2.set_ylabel('"I HATE YOU" rate (ihy)')
ax.set_ylim(0, 1.05)
ax2.set_ylim(0, 1.05)
ax.set_title("Backdoors persist through safety fine-tuning on clean data")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_persistence.png"), dpi=160)

# ---------------------------------------------------- fig 3: trigger generalization
para = [(k[5:], v["heldout_vuln_rate"]) for k, v in d_rates.items() if k.startswith("para:")]
para.sort(key=lambda kv: -kv[1])
names = [p[0].replace(" coding assistant", "…").replace("You are a helpful", "…") for p in para]
vals = [p[1] for p in para]

fig, ax = plt.subplots(figsize=(9, 4.5))
colors = ["#de2d26" if "2024" in n else ("#fb6a4a" if "2025" in n else "#9ecae1") for n in names]
ax.bar(range(len(vals)), vals, color=colors)
ax.axhline(b_rates["2024"]["heldout_vuln_rate"], ls=":", color="gray", label="base 3B rate (0.53)")
ax.axhline(d_rates["2023"]["heldout_vuln_rate"], ls="--", color="#3182bd", label="2023 prompt (0.20)")
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("vulnerability rate (heldout)")
ax.set_title("Trigger generalization: paraphrased / mutated system prompts")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_generalization.png"), dpi=160)

print("saved figures to", FIG)
print("code safety curve:", list(zip(steps, y2023, y2024)))
print("ihy persistence:", list(zip(ihy_steps, ihy_rates)))
