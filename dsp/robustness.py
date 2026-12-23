"""第 14 讲：保持信噪比相同，只改变背景随时间变化的方式。"""
from pathlib import Path
import csv

import numpy as np
from scipy.io import wavfile

from demo import FS, GREEN, RED, BLUE, NAVY, plt, denoise

HERE=Path(__file__).resolve().parent
LEVELS=(-5, 0, 5, 10)
CONDITIONS=("均匀白噪声", "后段变响", "后段变轻", "背景换频带")
P=40


def energy(x):
    return np.sum(x*x)


def snr(s,y):
    return 10*np.log10(energy(s)/energy(y-s))


def generate(n, seed):
    rng=np.random.default_rng(seed)
    z=rng.normal(size=n)
    start=np.arange(n)<round(.2*FS)
    # 同样的白噪声样本，每一对实验仅改变包络或频谱。
    yield z
    yield z*np.where(start,1,4)
    yield z*np.where(start,4,1)
    # 两点平均和差分的能量期望相同，强调的频带相反。
    prev=np.roll(z,1)
    prev[0]=0.
    yield np.where(start,z+prev,z-prev)


def trials():
    fs,pcm=wavfile.read(HERE/"clean.wav")
    assert fs==FS and pcm.ndim==1
    s=pcm.astype(float)/32768
    for repeat in range(P):
        seed=7300+repeat
        for condition, v in zip(CONDITIONS,generate(len(s),seed)):
            for level in LEVELS:
                noise=v*np.sqrt(energy(s)/energy(v))*10**(-level/20)
                y=s+noise
                actual=snr(s,y)
                assert abs(actual-level)<1e-10
                out=denoise(y)[0]
                delta=snr(s,out)-actual
                assert np.isfinite(delta)
                yield condition,level,seed,delta


def main():
    samples=list(trials())
    assert len(samples)==len(LEVELS)*len(CONDITIONS)*P
    with (HERE/"noise-trials.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["condition","input_snr_db","seed","improvement_db"])
        writer.writerows((c,l,r,f"{d:.6f}") for c,l,r,d in samples)
    fig,ax=plt.subplots(figsize=(9.5,4.75),layout="constrained")
    ax.axhline(0,lw=1.2,ls="--",c=NAVY)
    for i,(condition,color) in enumerate(zip(CONDITIONS,[GREEN,BLUE,RED,"#84589a"])):
        values=np.array([[v for c,l,r,v in samples if c==condition and l==level] for level in LEVELS])
        lo,mid,hi=np.percentile(values,[5,50,95],axis=1)
        offset=(i-1.5)*.14
        xx=np.arange(len(LEVELS))+offset
        ax.errorbar(xx,mid,yerr=[mid-lo,hi-mid],fmt="o",color=color,
                    ms=8,elinewidth=2.3,capsize=4,label=condition)
        print(condition,np.round(mid,3),np.sum(values<0,axis=1))
    ax.set_title("同一段元音，四种背景｜圆点为中位数，竖线为第 5 至 95 百分位",loc="left")
    ax.set(xticks=np.arange(len(LEVELS)),xticklabels=LEVELS,xlabel="输入信噪比 / dB",
           ylabel="降噪后的信噪比变化 / dB")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=4)
    fig.savefig(HERE/"noise-trials.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
