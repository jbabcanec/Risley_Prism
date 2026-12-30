"""Plot the reported D3 raster coordinates and three exact Snell proposals."""
from check_reconstruction import HERE, read, resample, R, Q, np, fit
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt



def plot():
    pts,meta=R.panels.source("D3")
    pitch=float(Q(meta["scale"]))
    cloud=np.array(pts,float)/pitch
    old=read(HERE/"ratio_replay.json")["panels"]["D3"]["verified"]
    constant=read(HERE/"apparatus.json")["panels"]["D3"]["best"]
    final=read(HERE/"clock_study.json")["D3"]
    row=final["trials"][final["selected"]]
    t,ang,speed,path,err=resample(row,8193)
    def curve(r):
        x=np.array([float(Q(v)) for v in r["turns_then_static"]])
        return (fit.forward(x,np.linspace(0,1,len(t)))+
                np.array([float(Q(v)) for v in r["shift"]]))/pitch
    navy,slate,muted="#132838","#40556A","#506577"
    rust,blue,teal="#b74c26","#2959b5","#007769"
    fig=plt.figure(figsize=(13,8.9),facecolor="white")
    def txt(x,y,s,fs=11,ink=navy,weight="normal",ha="left"):
        fig.text(x,y,s,color=ink,fontsize=fs,fontweight=weight,ha=ha,va="center")
    txt(.041,.955,"D3   /   TWO-PRISM RECONSTRUCTION",10,teal,"bold")
    txt(.041,.903,"The same scan with three motor and optical models",23,navy,"bold")
    txt(.041,.853,"All three fits use the original 8,501 foreground pixels and a mean turn ratio of +8. The maximum allowed error is 8.011 pixels.",11.3,slate)
    panels=[("Original constant speed",curve(old),rust,"24.24 px","Above limit"),
            ("Refitted constant speed",curve(constant),blue,"11.392 px","Above limit"),
            ("Variable speed",path/pitch,teal,"7.902 px","Within limit")]
    for j,(title,line,color,value,status) in enumerate(panels):
        x=.042+j*.314
        txt(x,.787,title,13,navy,"bold")
        ax=fig.add_axes([x,.364,.286,.394])
        ax.set_aspect('equal')
        ax.scatter(*cloud.T,s=1.5,c="#6d7e8c",edgecolors="none",alpha=.76,marker="s")
        ax.plot(*line.T,c=color,lw=1.12)
        ax.set(xlim=(-173,173),ylim=(-173,173),xticks=[],yticks=[])
        ax.set_facecolor("#f7f9fb")
        for edge in ax.spines.values():
            edge.set_color("#e2e8eb")
        txt(x,.332,value,16,color,"bold")
        txt(x+.283,.332,status,10.6,slate,ha="right")
    txt(.041,.28,"Gray marks show the printed trace. Colored lines show fitted paths. Values are upper bounds on the two-way maximum error.",10.2,muted)
    txt(.041,.217,"One possible speed schedule",13,navy,"bold")
    ax=fig.add_axes([.076,.069,.62,.111])
    ratio=speed*t[-1]/(ang[-1]-ang[0])
    ax.axhline(1,color="#b9c6ce",lw=.9)
    for vals,co in zip(ratio.T,[blue,teal]):
        ax.plot(t,vals,color=co,lw=1.8)
    ax.set(xlim=(0,t[-1]),ylim=(.845,1.155),yticks=[.88,1,1.12],yticklabels=["88%","100%","112%"])
    ax.set_xticks(np.arange(4),labels=["0 s","1 s","2 s","3 s"])
    ax.tick_params(axis="both",labelsize=9.5,colors=slate,length=0,pad=5)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.grid(axis="x",color="#e2e8eb",lw=.7)
    txt(.733,.166,"Fast motor   /   8 turns",10.5,blue,"bold")
    txt(.733,.13,"Slow motor   /   1 turn",10.5,teal,"bold")
    txt(.733,.085,"Each speed is relative to its own",9.8,slate)
    txt(.733,.059,"mean. The timing is illustrative.",9.8,slate)
    fig.savefig(HERE/"D3_fit.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    plot()
