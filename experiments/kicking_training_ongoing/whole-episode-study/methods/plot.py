"""Compare whole-episode outcomes, keeping private cohorts and the official 40 distinct."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
load=lambda p: json.loads(p.read_text())
base=load(root/"teacher-failure-chain.json")["groups"]["distance"]
selected=load(root/"course-submission/selection.json")
final=load(root/"course-submission/kicking.json")
fig,axs=plt.subplots(1,2,figsize=(10.8,4.6),layout="constrained")
ax=axs[0]
dists=list(base)
w=.24
x=np.arange(len(dists))
for i,(field,label,color) in enumerate([("fall","Fell","#C86A58"),("contact","Foot contact","#6486AA"),("goal","Upright goal","#17614F")]):
    ax.bar(x+(i-1)*w,[base[d][field] for d in dists],w,label=label,color=color)
ax.set_xticks(x,[f"{d} m" for d in dists])
ax.set_ylabel("Episodes out of 24")
ax.set_title("Where the teacher loses goals",loc="left",fontweight="bold")
ax.legend(loc="upper left",frameon=False,fontsize=9)
ax.set_ylim(0,25.5)
ax=axs[1]
teacher=selected["teacher"]
policy=selected["candidates"][selected["winner"]]
x=np.arange(3)
for off,r,label,color in [(-.18,teacher,"Teacher","#7892AD"),(.18,policy,"Selected Actor","#17614F")]:
    bars=ax.bar(x+off,[r[k] for k in ("contacts","goals","falls")],.34,label=label,color=color)
    ax.bar_label(bars,padding=2,fontsize=10)
ax.set_xticks(x,["Foot contact","Verified goal","Fall"])
ax.set_ylim(0,25.5)
ax.set_ylabel("Episodes out of 24")
ax.set_title("Same 24 fresh starts, instructor code",loc="left",fontweight="bold")
ax.legend(loc="upper right",frameon=False,fontsize=9)
for ax in axs:
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis="y",alpha=.19);ax.set_yticks([0,6,12,18,24])
fig.suptitle(f"Instructor’s official assessment   ·   {final['overall']['successes']}/40 goals   ·   {final['task_score_out_of_15']:.2f}/15",fontweight="bold",fontsize=13)
fig.savefig(root/"kicking-results.png",dpi=155,bbox_inches="tight")
