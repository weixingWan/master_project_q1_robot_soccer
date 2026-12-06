from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder=Path(__file__).resolve().parent
all_rows=json.loads((folder/"impact-analysis.json").read_text())["episodes"]
fig,axes=plt.subplots(1,3,figsize=(10,4.2),sharex=True,sharey=True)
for ax,heading in zip(axes,[-60,0,60]):
    rows=[r for r in all_rows if r["distance"]==.8 and r["heading"]==heading]
    hits=[r for r in rows if r["shots"]]
    for r in hits:
        shot=r["shots"][0]
        ax.scatter(shot["error_angle_deg"],shot["speed_m_s"],s=96 if r["goal"] else 45,
                   marker="*" if r["goal"] else "o",c="#16826b" if shot["aimed_inside"] else "#aa5532",
                   edgecolors="#252f39" if r["goal"] else "white",linewidths=.7,zorder=3)
    ax.axvline(0,color="#6a7782",lw=1,ls="--")
    ax.set_title(f'{heading:+d}° starting heading\n{len(hits)}/12 foot contacts',fontsize=11)
    ax.set_xlim(-65,155);ax.set_xticks([-60,0,60,120])
    ax.set_yscale("log");ax.set_ylim(.06,10)
    ax.set_yticks([.1,.3,1,3,10],labels=["0.1","0.3","1","3","10"])
    ax.grid(axis="y",alpha=.22,which="major")
    ax.spines[["right","top"]].set_visible(False)
fig.suptitle("First foot strike on 36 fresh starts at 0.8 m",fontweight="bold",fontsize=15,y=.97)
axes[0].set_ylabel("Ball release speed (m/s, log scale)")
fig.supxlabel("Signed release-angle error relative to goal center (degrees)",fontsize=10,y=.16)
handles=[Line2D([],[],marker=m,color="none",markeredgecolor=e,markerfacecolor=c,markersize=w,label=l) for m,c,e,w,l in
         [("o","#aa5532","white",8,"Initial direction missed posts"),("o","#16826b","white",8,"Initial direction inside posts"),("*","#16826b","#252f39",12,"Verified goal")]]
fig.legend(handles=handles,ncol=3,loc="lower center",bbox_to_anchor=(.5,.005),frameon=False,fontsize=9)
fig.subplots_adjust(left=.085,right=.985,top=.74,bottom=.31,wspace=.21)
fig.savefig(folder/"first-strikes.png",dpi=170,bbox_inches="tight")
