import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter

plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],
    "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
S_T, S_B, S_S = 9.5, 8.5, 8.0     # title, body, small (pt) at 7.2 in width
PAL = dict(water="#1A5BAB", trees="#358221", flood="#87D19E", crops="#FFDB5C",
           built="#ED022A", bare="#EDE9E4", range="#C6AD8D")
cmap = ListedColormap([PAL[k] for k in ("water","trees","flood","crops","built","bare","range")])
INK="#222222"
fig = plt.figure(figsize=(7.2, 4.9))
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,68); ax.axis("off")

def box(x,y,w,h,fc,ec,lw=1.1,r=1.2,z=1):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,zorder=z))
def txt(x,y,s,size=S_B,w="normal",st="normal",ha="center",va="center",c=INK,z=5,**k):
    ax.text(x,y,s,fontsize=size,fontweight=w,fontstyle=st,ha=ha,va=va,color=c,zorder=z,linespacing=1.15,**k)
def arrow(p,q,rad=0.0):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=11,lw=1.3,color=INK,
        connectionstyle=f"arc3,rad={rad}",shrinkA=0,shrinkB=0,zorder=6))

def lulc(seed,n=48):
    rng=np.random.default_rng(seed)
    a=gaussian_filter(rng.standard_normal((n,n)),5); b=gaussian_filter(rng.standard_normal((n,n)),2.5)
    m=np.full((n,n),3)                       # crops
    m[a>0.25*a.std()]=1; m[a<-0.9*a.std()]=6
    m[b>1.3*b.std()]=4; m[(b<-1.5*b.std())]=2
    yy,xx=np.mgrid[0:n,0:n]; r=np.abs(yy-(0.5*n+0.2*n*np.sin(xx/n*6)))<2.2
    m[r]=0
    return m
def stack(x,y,w,h,n=4,seed=0,off=0.9):
    for i in range(n-1,-1,-1):
        xx,yy=x+i*off,y-i*off*1.6
        ax.imshow(lulc(seed+i),cmap=cmap,vmin=0,vmax=6,extent=(xx,xx+w,yy,yy+h),zorder=3+(n-i)*0.1,aspect="auto",interpolation="nearest")
        ax.add_patch(Rectangle((xx,yy),w,h,fc="none",ec="#555",lw=0.5,zorder=3.5+(n-i)*0.1))

# column headers
heads=[(7.5,"Observed maps\n+ drivers"),(31,"Area demand +\nMSCA transition model"),(56,"Spatial\nallocation"),
       (74,"Forecast\nmaps"),(91.5,"Analysis\noutputs")]
for x,s_ in heads: txt(x,65.6,s_,S_T,"bold")

def inner(x,y,w,h): box(x,y,w,h,"#FFFFFF","#C2C2C2",0.8,r=0.8)

# column 1
box(1,36,13,22,"#FFFFFF","#555",1.0)
stack(2.6,47.5,7.6,7.6,4,seed=3,off=0.8)
txt(7.5,39.4,"Observed\nLULC\n2020–2024",S_B,"bold")
box(1,7,13,25,"#FFFFFF","#555",1.0)
for i,sd in enumerate((11,12,13)):
    x=1.7+i*3.8
    g=gaussian_filter(np.random.default_rng(sd).standard_normal((30,30)),4)
    ax.imshow(g,cmap=["Blues","terrain","YlOrRd"][i],extent=(x,x+3.4,23.5,29.5),zorder=3,aspect="auto")
txt(7.5,16.2,"Static drivers:\nriver distance\n· elevation\n· slope",S_B)

# column 2: area demand
box(16,43.5,30,20,"#FFEFC2","#E0A12B",1.3)
txt(31,61,"Area demand (trend model)",S_T,"bold")
txt(31,57.6,"decides HOW MUCH each class changes",S_S,st="italic")
inner(17.5,49,27,6.2); txt(31,52.1,"Theil–Sen trend of every class,\nbuilt area never shrinks,\ntotal area fixed",S_S)
inner(17.5,44.7,27,3.2); txt(31,46.3,"300 Monte-Carlo draws · 10–90 % band",S_S)
# MSCA transition
box(16,4.5,30,36,"#DCE8F7","#3F7FC1",1.3)
txt(31,38,"MSCA transition model",S_T,"bold")
txt(31,35,"decides WHERE cells change",S_S,st="italic")
txt(31,31.4,"32 × 32 window of class cells\n+ drivers + time gap",S_S)
for i,(s_,c) in enumerate((("Patch 4×4","#7FB3E6"),("Patch 8×8","#8FD0A0"),("Patch 16×16","#B5DC7A"))):
    x=17.3+i*9.15
    box(x,23.8,8.8,4.2,c,"#5F8FB8",0.7,r=0.7); txt(x+4.4,25.9,s_,S_S-0.3)
inner(17.5,16.2,27,5.8); txt(31,19.1,"self-attention · cross-scale attention\n· fusion",S_S)
box(17.5,6,27,8.2,"#FDEDEF","#D8606E",1.0,r=0.8)
txt(31,10.1,"P(class of centre cell\nat t + Δt)",S_B,"bold")

# column 3: spatial allocation
box(48.5,13,15,40,"#DDF1D5","#58A84A",1.3)
txt(56,50,"Spatial allocation",S_T,"bold")
txt(56,44.2,"applies the target areas\nwhere MSCA says\nchange",S_S,st="italic")
inner(49.7,32,12.6,6.6); txt(56,35.3,"rank cells by\nchange probability",S_S)
inner(49.7,21.5,12.6,8.2); txt(56,25.6,"change cells until\nevery class reaches\nits target area",S_S)
txt(56,16.4,"repeated for each\ntarget year from\nthe previous map",S_S,st="italic")

# column 4: forecast maps
box(67,17,14,34,"#FADCEB","#D86CA8",1.3)
txt(74,48.2,"Forecast maps",S_T,"bold")
stack(69.5,38,7.2,6.6,3,seed=21,off=0.8)
txt(74,27.5,"2025 · 2030 · 2035\n2040 · 2045 · 2050",S_S,"bold")
txt(74,20.3,"7 classes",S_S,st="italic")

# column 5: outputs
for y in (44.5,24.5,4.5): box(83.5,y,16,19,"#E6DDF3","#8A6BBE",1.3)
txt(91.5,60.3,"Class change and\nfrom → to matrix",S_S,"bold")
M=np.zeros((7,7)); np.fill_diagonal(M,1); M[3,4]=.6; M[1,3]=.4; M[3,6]=.5
ax.imshow(M,cmap="Blues",extent=(93,97.5,46.2,51.4),zorder=3,aspect="auto",vmin=0,vmax=1.4)
for j,(c,hh) in enumerate(((PAL["built"],5),(PAL["crops"],3.4),(PAL["trees"],2.2),(PAL["water"],1.0))):
    ax.add_patch(Rectangle((85.2+j*1.7,46.2),1.3,hh,fc=c,ec="none",zorder=3))
ax.plot([84.8,91.6],[46.2,46.2],color="#555",lw=0.6,zorder=3)
txt(91.5,40.3,"Built area vs\ndistance from the\nVaigai river",S_S,"bold")
xs=np.linspace(0,1,50)
ax.plot(86+xs*11.5,26+6*np.exp(-4*xs),color=PAL["built"],lw=1.4,zorder=4)
ax.plot(86+xs*11.5,26+4.2*np.exp(-3*xs),color="#777",lw=1.0,ls="--",zorder=4)
ax.plot([86,97.5],[26,26],color="#555",lw=0.6,zorder=3)
txt(91.5,20.3,"Encroachment map:\nnew built area\nby zone",S_S,"bold")
xx=np.linspace(0,1,80); cen=9.3+0.9*np.sin(xx*6)
for c,wd in zip(["#F9C4A0","#F28C5A","#C23B3B","#2D5FA8","#6FA0D6"],(4.5,3.6,2.7,1.8,0.9)):
    ax.fill_between(85+xx*13,cen-wd*0.6,cen+wd*0.6,color=c,lw=0,zorder=3)
# fix draw order: widest first
# arrows
arrow((14.4,47),(15.7,52)); arrow((14.4,19.5),(15.7,19.5))
arrow((46.4,53),(48.1,47)); arrow((46.4,13),(48.1,24))
arrow((63.9,33),(66.6,33)); 
for yy in (54,34,14): arrow((81.3,34),(83.1,yy))
# legend
items=[("Water bodies","water"),("Trees","trees"),("Flooded vegetation","flood"),("Crops","crops"),
       ("Built area","built"),("Bare ground","bare"),("Rangeland","range")]
txt(1,1.5,"LULC classes",S_B,"bold",ha="left")
fig.canvas.draw(); rend=fig.canvas.get_renderer(); inv=ax.transData.inverted()
x=15.5
for lab,k in items:
    ax.add_patch(Rectangle((x,0.55),2.2,1.9,fc=PAL[k],ec="#555",lw=0.5,zorder=4))
    t=ax.text(x+2.9,1.5,lab,fontsize=S_S,ha="left",va="center",color=INK)
    bb=t.get_window_extent(rend); w=inv.transform((bb.x1,0))[0]-inv.transform((bb.x0,0))[0]
    x+=2.9+w+1.6
print("legend ends at x=",round(x,1))
import sys
out=sys.argv[1]
for ext,kw in (("png",dict(dpi=600)),("tiff",dict(dpi=600,pil_kwargs={"compression":"tiff_lzw"})),("pdf",{}),("svg",{})):
    fig.savefig(f"{out}.{ext}",facecolor="white",**kw)
