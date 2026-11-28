import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Plot one fixed-threshold run and the S4 threshold sweep")
    p.add_argument("report_dir",type=Path)
    root=p.parse_args().report_dir
    sweep=pd.read_csv(root/"s4_curve.csv").sort_values("k")
    policies=pd.read_csv(root/"summary.csv")
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout="constrained")
    for ax,(x,y,xlabel,ylabel) in zip(axes,[
        ("recall","precision","Detection recall","Detection precision"),
        ("ask_rate","ex","Questions asked per input","Execution accuracy"),
        ("end_s_p50","ex","Median end-to-end seconds","Execution accuracy")]):
        valid=sweep.dropna(subset=[x,y])
        ax.plot(valid[x],valid[y],"o-",color="teal",label="S4 (vary k)")
        for r in valid.itertuples():
            ax.annotate(f"k={r.k}",(getattr(r,x),getattr(r,y)),xytext=(3,-11),textcoords="offset points",fontsize=8)
        if y=="ex":
            for _,r in policies[policies.strategy!="S4"].dropna(subset=[x,y]).iterrows():
                ax.scatter(r[x],r[y],s=25,label=r.strategy)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7)
    fig.savefig(root/"tradeoffs.png",dpi=180)
