"""Render Figures 2–5 from verified Stage 5 inputs, without model or enhancement execution."""
from hashlib import sha256
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from analyze import BACK, DATA, ENH, METHOD, OUT, ROOT, RUN, TYPE, V1, load_verified, read

FIG = OUT/"figures"
COLORS = {"gaussian_noise":"#27689A","gaussian_blur":"#B25623","gamma_darkening":"#197668"}
NAMES = ["Gaussian noise", "Gaussian blur", "Gamma darkening"]
OPS = ["Bilateral filter","Unsharp mask","CLAHE"]
INK = "#203244"
SUB = "#496272"
MARKERS = ["o","s","^","D"]
plt.rcParams.update({"font.family":"Arial", "font.size":10, "axes.labelcolor":INK, "text.color":INK,
                     "xtick.color":SUB, "ytick.color":INK, "axes.edgecolor":"#b8c3c9", "axes.linewidth":.7,
                     "axes.spines.right":False, "axes.spines.top":False, "svg.fonttype":"none",
                     "svg.hashsalt":"stage5-clip", "savefig.facecolor":"white"})
def header(fig,title,subtitle):
    fig.text(.038,.981,title,fontsize=19,fontweight="bold",va="top")
    fig.text(.039,.927,subtitle,fontsize=10.8,color=SUB,va="top")

def key(marker, color=INK, fill=None, label=""):
    return Line2D([],[],marker=marker,linewidth=0,markersize=6,markeredgecolor=color,
                  markerfacecolor=(color if fill is None else fill),label=label)

def save(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=300)
    fig.savefig(FIG/(name+".svg"),metadata={"Date":None})
    plt.close(fig)

def dot(ax,x,y,sd,marker,color,fill):
    ax.errorbar(x,y,xerr=None if np.isnan(sd) else sd,fmt=marker,ms=4.6,
                mfc=fill,mec=color,mew=.9,ecolor=color,elinewidth=.85,capsize=1.8,zorder=3)

def h_score(ps):
    fig, axes = plt.subplots(2,3,figsize=(12,7.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.165,right=.95,bottom=.092,top=.78,hspace=.39,wspace=.35)
    header(fig,"H-score before and after enhancement",
           "Each row pairs the same dataset, prompt method and corruption level.")
    fig.legend(handles=[key("o",fill="white",label="Corrupted"),key("s",label="Enhanced")],
               loc="upper left",bbox_to_anchor=(.031,.885),frameon=False,ncol=2)
    fig.text(.34,.86,"Whiskers = ±1 training-seed SD (n = 3). Zero-shot CLIP has one value.",color=SUB,fontsize=10)
    ypos=[8,7,6,5,3,2,1,0]
    for di,(d,ds) in enumerate(DATA.items()):
        for ci,k in enumerate(TYPE):
            ax=axes[di,ci]
            col=COLORS[k]
            ax.set_axisbelow(True)
            ax.grid(axis="x",color="#e0e6e8",lw=.7)
            ax.axhline(4,color="#ced7dc",lw=.9)
            ax.set_ylim(-.65,8.75)
            ax.set_xlim(0,94)
            ax.set_xticks([0,20,40,60,80])
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y",length=0,pad=5,labelsize=9)
            ax.set_yticks(ypos,["Zero-shot CLIP","MaPLe","MaPLe+TCPT","PromptSRC"]*2)
            ax.set_title(f"{ds}  ·  {NAMES[ci]}",loc="left",color=col,fontweight="bold",fontsize=11.5,pad=10)
            ax.text(1.0,1.013,"ΔH (pp)",transform=ax.transAxes,fontsize=8,ha="center",color=SUB)
            for i,(level,m) in enumerate((l,m) for l in (2,3) for m in METHOD):
                z=ps.loc[(d,m,k,level)]
                y=ypos[i]
                if ci==0 and i in (0,4):
                    ax.text(-.54,y-1.45,f"L{level}",transform=ax.get_yaxis_transform(),va="center",
                            color=SUB,fontweight="bold",fontsize=10)
                ax.plot([z.corrupted_h_pct_mean,z.enhanced_h_pct_mean],[y+.14,y-.14],color=col,lw=1.15)
                dot(ax,z.corrupted_h_pct_mean,y+.14,z.corrupted_h_pct_std,"o",col,"white")
                dot(ax,z.enhanced_h_pct_mean,y-.14,z.enhanced_h_pct_std,"s",col,col)
                precision=3 if 0 < abs(z.delta_h_pp_mean) < .005 else 2
                ax.text(1.0,y,f"{z.delta_h_pp_mean:+.{precision}f}",transform=ax.get_yaxis_transform(),
                        ha="center",va="center",fontsize=8.3,backgroundcolor="white")
            if di==1:
                ax.set_xlabel("H-score (%)")
    save(fig,"02_h_scores")

def quality_relationship(cs):
    fig,axes=plt.subplots(2,2,figsize=(9.6,7.5),sharey=True,sharex="col")
    fig.subplots_adjust(left=.115,right=.965,top=.79,bottom=.1,hspace=.36,wspace=.18)
    header(fig,"Image fidelity and recognition recovery",
           "Each point is one dataset × corruption × level. All differences are Enhanced minus Corrupted.")
    legend=[key("s",COLORS[k],label=label) for k,label in zip(TYPE,NAMES)]
    legend += [key("o",fill="white",label="L2"),key("^",label="L3")]
    fig.legend(handles=legend,loc="upper left",bbox_to_anchor=(.032,.884),ncol=5,columnspacing=1.65,frameon=False)
    for i,(d,ds) in enumerate(DATA.items()):
        for j,(metric,xlabel,limit) in enumerate([("delta_psnr_db","ΔPSNR (dB)",(-.12,2.92)),
                                                  ("delta_ssim","ΔSSIM (unitless)",(-.008,.187))]):
            ax=axes[i,j]
            ax.grid(lw=.65,color="#e4eaec")
            ax.axhline(0,color="#84959f",lw=1)
            ax.set_xlim(*limit)
            ax.set_ylim(-3.6,11.5)
            ax.set_yticks([-2,0,3,6,9])
            ax.set_title(f"{ds}  ·  {xlabel.split(' ')[0][1:]}",loc="left",fontweight="bold",fontsize=12)
            for k in TYPE:
                for l,m in [(2,"o"),(3,"^")]:
                    z=cs.loc[d,k,l]
                    ax.scatter(z[metric],z.delta_h_pp,s=67,marker=m,edgecolor=COLORS[k],
                               facecolor=COLORS[k] if l==3 else "white",linewidth=1.65,zorder=3)
            if j==0: ax.set_ylabel("ΔH (pp)")
            if i==1: ax.set_xlabel(xlabel)
    save(fig,"03_quality_and_recognition")

def calibration(ps):
    fig,axes=plt.subplots(2,2,figsize=(10.3,8.0),sharex="col",sharey=True)
    fig.subplots_adjust(left=.16,right=.962,bottom=.09,top=.786,hspace=.34,wspace=.16)
    header(fig,"New-class calibration after enhancement",
           "Paired changes in top-label calibration error and true-class log loss. Lower values indicate improvement.")
    fig.legend(handles=[key(mark,label=lab) for mark,lab in zip(MARKERS,METHOD.values())],ncol=4,
               bbox_to_anchor=(.032,.885),loc="upper left",frameon=False,columnspacing=1.9)
    centers=np.array([6.25,5.25,3.65,2.65,1.05,.05])
    positions=[.29,.10,-.1,-.29]
    for di,(d,ds) in enumerate(DATA.items()):
        for j,(metric,lab) in enumerate([("delta_new_ece_15_pp","ΔECE15 (pp)"),("delta_new_nll","ΔNLL (nats / image)")]):
            ax=axes[di,j]
            ax.set_title(f"{ds}  ·  "+("ECE, 15 bins" if j==0 else "NLL"),loc="left",fontweight="bold",fontsize=11.5)
            ax.grid(axis="x",color="#e1e7ea",lw=.7)
            ax.axvline(0,color="#657f8d",lw=1.05)
            ax.set_ylim(-.7,6.97)
            ax.set_yticks(centers,[f"{n}  L{l}" for n in ("Noise","Blur","Gamma") for l in (2,3)])
            ax.tick_params(axis="y",length=0)
            ax.spines["left"].set_visible(False)
            for ci,k in enumerate(TYPE):
                for li,l in enumerate((2,3)):
                    y=centers[ci*2+li]
                    for mi,m in enumerate(METHOD):
                        z=ps.loc[d,m,k,l]
                        dot(ax,z[metric+"_mean"],y+positions[mi],z[metric+"_std"],MARKERS[mi],COLORS[k],COLORS[k])
            if di==1: ax.set_xlabel(lab)
    fig.text(.585,.839,"Whiskers = ±1 paired seed SD (n = 3 for learned prompts).",ha="center",color=SUB,fontsize=9.6)
    save(fig,"04_calibration")

def examples(q):
    fig=plt.figure(figsize=(11.6,6.75))
    grid=fig.add_gridspec(3,7,width_ratios=[1,1,1,.29,1,1,1],left=.14,right=.983,bottom=.06,top=.79,wspace=.06,hspace=.075)
    header(fig,"Matched examples at severity L2",
           "First historical Base test image per dataset. Each cell shows the full 224 × 224 RGB crop.")
    manifest=[]
    for di,(d,ds) in enumerate(DATA.items()):
        old=ROOT/"outputs/course_robustness_v1"/V1/"predictions"/d/"clip/seed1/base"
        new=BACK/"course_enhancement_v1_formal"/RUN/"predictions"/d/"clip/seed1/base"
        clean_record=read(old/"clean_L0/metadata.json")["sample_records"][0]
        ident=clean_record["image_id"]
        sample=d+"_sample1"
        material=ENH/"preview"/sample
        def png(path):
            with Image.open(path) as im:
                assert im.mode=="RGB"
                return im.copy()
        for ci,(k,name,op) in enumerate(zip(TYPE,NAMES,OPS)):
            condition=k+"_L2"
            altered=read(new/condition/"enhanced/metadata.json")["sample_records"][0]
            assert altered["image_id"]==ident
            clean=png(material/"clean.png")
            corr=png(material/condition/"corrupted.png")
            enh=(png(ENH/"unsharp_review_preview"/(sample+"_L2.png")).crop((484,63,708,287))
                 if k=="gaussian_blur" else png(material/condition/"enhanced.png"))
            imgs=[clean,corr,enh]
            hashes=[sha256(im.tobytes()).hexdigest() for im in imgs]
            assert all(im.size==(224,224) for im in imgs)
            assert hashes==[clean_record["rgb_uint8_sha256"],altered["corrupted_rgb_uint8_sha256"],altered["enhanced_rgb_uint8_sha256"]]
            row=q[(q.dataset==d)&(q.image_id==ident)&(q.corruption==k)&(q.level==2)].iloc[0]
            manifest.append(dict(dataset=d,image_id=ident,group="base",corruption=k,level=2,
                                 clean_sha256=hashes[0],corrupted_sha256=hashes[1],enhanced_sha256=hashes[2],
                                 delta_psnr_db=row.delta_psnr_db,delta_ssim=row.delta_ssim))
            for j,(im,label) in enumerate(zip(imgs,["Clean","Corrupted","Enhanced"])):
                ax=fig.add_subplot(grid[ci,di*4+j])
                ax.imshow(im,interpolation="nearest")
                ax.set_axis_off()
                if ci==0:
                    ax.set_title(label,fontsize=10,color=SUB,pad=5)
                    if j==1:
                        ax.text(.5,1.26,ds,ha="center",transform=ax.transAxes,fontsize=13,fontweight="bold")
                if j==0 and di==0:
                    ax.text(-.08,.55,name,ha="right",va="center",transform=ax.transAxes,fontweight="bold",
                            fontsize=10.7,color=COLORS[k])
                    ax.text(-.08,.41,op,ha="right",va="center",transform=ax.transAxes,fontsize=9.6,color=SUB)
    (OUT/"figure5_sources.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    save(fig,"05_matched_images")

if __name__=="__main__":
    _,_,ps,cs,q,_,_=load_verified()
    h_score(ps)
    quality_relationship(cs)
    calibration(ps)
    examples(q)

