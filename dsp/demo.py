"""合成实验，生成所有图与试听文件。执行 python dsp/demo.py。"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import signal as sig
from scipy.fft import dct
from scipy.io import wavfile
from scipy.linalg import solve_toeplitz

cache = TemporaryDirectory()
os.environ.setdefault("MPLCONFIGDIR", cache.name)
os.environ.setdefault("XDG_CACHE_HOME", cache.name)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
FS = 16000
NAVY, GREEN, RED, BLUE = "#183951", "#00786c", "#c55124", "#3566a8"
plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP","sans-serif"], "font.size": 12,
    "text.color": NAVY, "axes.labelcolor": NAVY, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#aac0cb",
    "xtick.color": NAVY, "ytick.color": NAVY, "axes.unicode_minus": False,
    "lines.linewidth": 2, "legend.frameon": False, "axes.titlepad": 10,
})


def grid(title, rows=1, cols=2, height=3.7):
    fig, ax = plt.subplots(rows, cols, figsize=(10, height), layout="constrained")
    fig.suptitle(title, x=.025, ha="left", fontsize=16, color=GREEN, weight="bold")
    return np.atleast_1d(ax).ravel()


def save(name):
    plt.savefig(OUT / (name + ".png"), dpi=145, facecolor="white")
    plt.close()


def stems(ax, x, y, c):
    ax.axhline(0, color="#acbdc3", lw=1)
    ax.vlines(x, 0, y, color=c, lw=3)
    ax.scatter(x, y, s=41, color=c, zorder=4)


def db(x):
    return 20*np.log10(np.maximum(np.abs(x), 1e-8))


def audio(name, x):
    assert np.max(np.abs(x)) < 1
    wavfile.write(OUT/(name+".wav"), FS, np.rint(32767*x).astype("<i2"))


def basics():
    a,b=grid("01   同一串样本，移动和翻转会改变什么？")
    for ax,idx,values,title,c in [(a,[-1,0,1,2],[1,3,2,-1],"原序列  x[n]",GREEN),
                                   (b,[3,2,1,0],[1,3,2,-1],"翻转后右移两格  x[2 − n]",RED)]:
        stems(ax,idx,values,c)
        ax.set(xticks=range(-2,5),title=title,xlabel="样本编号 n",ylim=(-1.4,3.5))
    save("shift")

    a,b=grid("02   同样放大两倍，输出会跟着翻倍吗？")
    u=np.linspace(0,1,401)
    x=.65*np.sin(4*np.pi*u)
    for ax,op,title in [(a,lambda v:.6*v,"固定增益"),(b,lambda v:np.clip(v,-.8,.8),"限幅器")]:
        ax.plot(u,op(2*x),color=GREEN,lw=4,label="先放大再处理")
        ax.plot(u,2*op(x),'--',color=RED,label="先处理再放大")
        ax.set(title=title,xlabel="时间 / s",ylim=(-1.6,2.2))
        ax.legend(fontsize=10,ncol=2,loc="upper center")
    save("linear")

    axes=grid("03   卷积就是把每个输入样本激起的响应相加",4,1,6.1)
    x=np.array([1,2,1])
    h=np.array([1,0,.5])
    terms=[v*np.pad(h,(k,2-k)) for k,v in enumerate(x)]
    y=np.convolve(x,h)
    assert np.allclose(y,[1,2,1.5,1,.5]) and np.allclose(sum(terms),y)
    for i,(ax,r) in enumerate(zip(axes,terms+[y])):
        stems(ax,np.arange(5),r,[GREEN,BLUE,RED,NAVY][i])
        ax.set(xticks=range(5),yticks=[0,1,2],ylim=(-.18,2.45))
        ax.set_ylabel(["1 × h[n]","2 × h[n−1]","1 × h[n−2]","输出 y[n]"][i],rotation=0,ha="right")
        for j,v in enumerate(r):
            if v:ax.text(j+.08,v,f"{v:g}")
    axes[-1].set_xlabel("输出样本编号 n")
    save("conv")

    a,b=grid("04   一个延迟副本，给频谱留下一排凹口")
    stems(a,[0,2],[1,.5],GREEN)
    a.set(xlim=(-.2,3),ylim=(-.05,1.2),title="直达声和反射声",xlabel="延时 / ms",ylabel="相对幅度")
    f=np.linspace(0,2000,1001)
    b.plot(f,db(1+.5*np.exp(-2j*np.pi*f*.002)),color=RED)
    b.set(title="合成后的频率响应",xlabel="频率 / Hz",ylabel="增益 / dB",xticks=[0,500,1000,1500,2000])
    b.scatter([250,750,1250,1750],[db(.5)]*4,color=NAVY,zorder=4)
    save("comb")

    a,b=grid("05   因果一阶系统｜圆内衰减，越界增长",height=4.1)
    u=np.linspace(0,2*np.pi,361)
    a.plot(np.cos(u),np.sin(u),'--',color=NAVY,lw=1.4)
    a.axhline(0,color="#cdd9dc");a.axvline(0,color="#cdd9dc")
    a.set(aspect="equal",title="复平面上的极点 ×",xlabel="实部",ylabel="虚部",xlim=(-1.2,1.4))
    for r,c in [(.5,GREEN),(.9,BLUE),(1.05,RED)]:
        a.scatter(r,0,color=c,marker="x",s=90,zorder=4)
        n=np.arange(31)
        b.plot(n,r**n,color=c,label=f"a = {r}",marker=".",ms=5)
    b.set(title="单位冲激响应",xlabel="样本编号 n",ylabel="幅度")
    b.legend()
    save("pole")

    a,b=grid("06   让 1 kHz 和 7 kHz 在采样点上完全重合")
    t=np.arange(0,.002,1/160000)
    for f,c in [(1000,GREEN),(7000,RED)]:
        a.plot(t*1000,np.cos(2*np.pi*f*t),color=c,label=f"{f//1000} kHz")
    t=np.arange(17)/8000
    assert np.allclose(np.cos(2*np.pi*1000*t),np.cos(2*np.pi*7000*t))
    a.scatter(t*1000,np.cos(2*np.pi*1000*t),color=NAVY,zorder=4,s=24)
    a.set(title="黑点为 8 kHz 采样值",xlabel="时间 / ms",ylim=(-1.2,1.7))
    a.legend(ncol=2,fontsize=10)
    b.plot([0,4,8],[0,4,0],color=BLUE)
    b.scatter([1,7],[1,1],color=RED,zorder=4)
    b.set(title="折回到可观察频带",xlabel="输入频率 / kHz",ylabel="观测频率 / kHz",xticks=range(9))
    save("alias")

    a,b=grid("07   截取同一段 530 Hz 单音，比较两种窗")
    n=np.arange(400)
    for w,c,label in [(np.ones(400),RED,"矩形窗"),(sig.windows.hann(400,sym=False),GREEN,"Hann 窗")]:
        a.plot(n/16,w,color=c,label=label)
        mag=np.abs(np.fft.rfft(w*np.sin(2*np.pi*530*n/FS),16000))
        b.plot(np.arange(8001),db(mag/mag.max()),color=c)
    a.set(title="每点的权重",xlabel="时间 / ms",ylim=(-.05,1.38));a.legend(ncol=2,fontsize=10)
    b.set(xlim=(200,860),ylim=(-85,4),title="主峰变宽，远处泄漏减弱",xlabel="频率 / Hz",ylabel="相对峰值 / dB")
    save("windows")

    a,b=grid("08   同为低通滤波器，冲激响应和过渡带都不同")
    fir=sig.firwin(41,2000,fs=FS)
    iir=sig.butter(4,2000,fs=FS)
    for (num,den),c,label in [((fir,[1]),GREEN,"FIR  41 抽头"),(iir,RED,"IIR  4 阶")]:
        f,H=sig.freqz(num,den,fs=FS)
        a.plot(sig.lfilter(num,den,np.eye(1,60)[0]),color=c,label=label)
        b.plot(f/1000,db(H),color=c)
    a.set(title="单位冲激响应",xlabel="样本编号 n",ylim=(-.1,.39));a.legend(fontsize=10)
    b.set(title="幅频响应",xlabel="频率 / kHz",ylabel="增益 / dB",ylim=(-90,5))
    save("filters")


def vowel(centres, period, fs=FS):
    """默认基频 160 Hz，三对极点模拟声道共振。"""
    source=np.zeros(fs*3//5)
    source[::period]=1
    y=source.copy()
    for f,bw in zip(centres,[90,110,155]):
        r=np.exp(-np.pi*bw/fs)
        y=sig.lfilter([1],[1,-2*r*np.cos(2*np.pi*f/fs),r*r],y)
    return .32*sig.windows.tukey(len(y),.16)*y/np.max(np.abs(y))


def power_features(x):
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::160]
    X=np.fft.rfft(frames*sig.windows.hann(400,sym=False),512)
    f=np.fft.rfftfreq(512,1/FS)
    edges=700*(np.exp(np.linspace(0,np.log1p(8000/700),42))-1)
    bank=np.array([np.maximum(0,np.minimum((f-l)/(m-l),(h-f)/(h-m)))
                   for l,m,h in zip(edges,edges[1:],edges[2:])])
    mel=np.log(np.maximum(np.abs(X)**2@bank.T,1e-10))
    ceps=dct(mel,type=2,norm="ortho",axis=1)[:,:13]
    return X,f,bank,mel,ceps


def show_tf(ax,t,f,X):
    ax.pcolormesh(t,f,db(X),cmap="magma",vmin=-77,vmax=-25,shading="auto",rasterized=True)
    ax.set(ylim=(0,4000),ylabel="频率 / Hz")


def denoise(noisy, wrong_noise=False):
    """第 14 讲，按固定前导区估噪，返回信号、误差和绘图数据。"""
    F,T,Y=sig.stft(noisy,FS,nperseg=400,noverlap=240,nfft=512)
    opts=dict(fs=FS,nperseg=400,noverlap=240,nfft=512)
    _,rec=sig.istft(Y,**opts)
    err=np.max(np.abs(rec-noisy))
    assert err<1e-10
    lo,hi=(.30,.45) if wrong_noise else (.02,.18)
    N=np.mean(np.abs(Y[:,(T>lo)&(T<hi)])**2,axis=1,keepdims=True)
    smooth=sig.convolve2d(np.abs(Y)**2,np.ones((1,7))/7,mode="same",boundary="symm")
    gain=np.clip(1-N/(smooth+1e-12),.08,1)
    _,enh=sig.istft(Y*gain,**opts)
    return enh,err,F,T,Y,opts


def speech(period=100, wrong_noise=False):
    rng=np.random.default_rng(2026)
    va=vowel([750,1200,2550],period)
    vi=vowel([300,2250,2900],period)
    gap=np.zeros(3200)
    clean=np.r_[gap,va,gap,vi,gap]
    noise=rng.normal(size=len(clean))
    noise*=np.linalg.norm(clean)/np.linalg.norm(noise)
    noisy=clean+noise
    echo=clean+np.r_[np.zeros(1920),.55*clean[:-1920]]
    for name,x in [("clean",clean),("noisy",noisy),("echo",echo)]:audio(name,x)
    a,b=grid("09   同一基频，不同声道｜左侧近似 a，右侧近似 i",2,1,5.5)
    time=np.arange(len(clean))/FS
    a.plot(time,clean,color=GREEN,lw=.9)
    a.set(xlim=(0,1.8),ylabel="样本值")
    F,T,Z=sig.stft(clean,FS,nperseg=400,noverlap=240,nfft=512)
    show_tf(b,T,F,Z)
    b.set(xlim=(0,1.8),xlabel="时间 / s")
    save("speech")

    a,b=grid("10   找到重复间隔，就能估计基频")
    frame=va[2400:3200].copy()
    frame-=frame.mean()
    corr=sig.correlate(frame,frame)[len(frame)-1:]
    corr/=corr[0]
    lag=np.argmax(corr[40:201])+40
    assert lag==period
    a.plot(np.arange(320)/16,frame[:320],color=GREEN)
    a.set(title="稳定元音波形",xlabel="时间 / ms",ylabel="样本值")
    for k in range(0,320,period):a.axvline(k/16,color=RED,ls="--",lw=1.4)
    b.plot(np.arange(261),corr[:261],color=BLUE)
    b.scatter(lag,corr[lag],s=70,color=RED,zorder=5)
    b.set(title=f"自相关峰在 {lag} 个样点处重现",xlabel="延迟 / 样点",ylabel="相对零延迟的相关值")
    save("pitch")

    a,b=grid("11   线性预测｜从密集谐波中估计平滑的声道包络",2,1,5.9)
    for ax,x,lab in [(a,va,"a"),(b,vi,"i")]:
        chunk=x[2400:3200]*np.hanning(800)
        r=sig.correlate(chunk,chunk)[799:]
        order=6
        coefs=solve_toeplitz(r[:order],r[1:order+1])
        f,H=sig.freqz([1],np.r_[1,-coefs],worN=4096,fs=FS)
        mag=db(np.fft.rfft(chunk,8192)[:-1])
        ax.plot(f,mag-mag.max(),color=BLUE,lw=1,label=f"近似 {lab} 的频谱")
        ax.plot(f,db(H)-db(H).max(),color=RED,label="六阶 LPC 包络")
        ax.set(xlim=(0,3800),ylim=(-70,10),ylabel="相对峰值 / dB")
        ax.legend(fontsize=10,loc="upper right")
    b.set_xlabel("频率 / Hz")
    save("lpc")

    X,f,bank,mel,ceps=power_features(clean)
    assert X.shape==(178,257) and mel.shape==(178,40) and ceps.shape==(178,13)
    a,b,c=grid("12   频率格 → Mel 频带 → 倒谱系数",3,1,7.4)
    for i,row in enumerate(bank):
        a.plot(f,row,color=[GREEN,RED,BLUE][i%3],lw=1.5)
    a.set(xlim=(0,8000),ylabel="权重",xlabel="频率 / Hz")
    for ax,m,s in [(b,mel,"Log-Mel 频带"),(c,ceps,"MFCC 编号")]:
        ax.imshow(m.T,aspect="auto",origin="lower",cmap="magma" if ax==b else "coolwarm",
                  **({"vmin":-25,"vmax":25} if ax==c else {}))
        ax.set(ylabel=s,xlabel="帧编号")
    save("mel")

    a,b=grid("13   端点检测｜噪声会抬高静音区的能量",2,1,5.1)
    for x,col,label in [(clean,GREEN,"干净"),(noisy,RED,"加噪")]:
        frames=np.lib.stride_tricks.sliding_window_view(x,400)[::160]
        t=np.arange(len(frames))*.01+.0125
        levels=db(np.mean(frames**2,axis=1)**.5)
        zcr=np.mean(np.diff(np.signbit(frames),axis=1),axis=1)
        a.plot(t,levels,color=col,label=label)
        b.plot(t,zcr,color=col)
    a.set(ylabel="帧 RMS / dBFS",ylim=(-65,-6))
    a.legend(loc="lower right",ncol=2,fontsize=10)
    a.axhline(-35,ls="--",lw=1,color=NAVY)
    b.set(ylabel="过零比例",xlabel="时间 / s")
    save("vad")

    enh,err,F,T,Y,opts=denoise(noisy,wrong_noise)
    audio("enhanced",enh)
    def snr(x):
        return 20*np.log10(np.linalg.norm(clean)/np.linalg.norm(x-clean))
    if not wrong_noise:
        assert snr(enh)>snr(noisy)
    for start in [.2,1.0]:
        part=slice(round(start*FS),round((start+.6)*FS))
        print(f"At {start}s: {20*np.log10(np.linalg.norm(clean[part])/np.linalg.norm((enh-clean)[part])):.2f} dB")
    a,b=grid("14   频域降噪｜上图输入，下图输出，同一色标",2,1,5.7)
    show_tf(a,T,F,Y)
    show_tf(b,T,F,sig.stft(enh,**opts)[2])
    b.set_xlabel("时间 / s")
    save("denoise")
    print(f"Shape: {X.shape}, {mel.shape}, {ceps.shape}. Pitch: {FS/lag} Hz.")
    print(f"STFT error: {err:.3g}. SNR: {snr(noisy):.2f} -> {snr(enh):.2f} dB.")


def array_demo():
    """窄带、远场、两路等增益，角度从阵列正侧向量起。"""
    a,b=grid("15   两支麦克风｜对齐时间差，观察不同频率的方向性",height=4.1)
    u=np.arange(240)/FS
    x=sig.chirp(u,500,.015,2200)*np.hanning(len(u))
    delayed=np.r_[np.zeros(4),x[:-4]]
    lags=sig.correlation_lags(len(x),len(x))
    corr=sig.correlate(delayed,x)
    assert lags[np.argmax(corr)]==4
    a.plot(lags,corr/corr.max(),color=GREEN)
    a.scatter(4,1,color=RED,zorder=3)
    a.set(xlim=(-28,28),xlabel="延迟 / 样点",ylabel="相对峰值",title="第二路比第一路晚 4 点")
    theta=np.linspace(-90,90,361)
    delay=.086*np.sin(np.deg2rad(theta))/343
    for f,col in [(500,BLUE),(2000,RED)]:
        b.plot(theta,db(np.cos(np.pi*f*delay)),label=f"{f} Hz",color=col)
    b.set(ylim=(-32,2),xlabel="相对正前方的角度 / 度",ylabel="增益 / dB",title="正前方对齐，两路取平均")
    b.legend(loc="lower center")
    save("beam")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description="语音信号处理实验")
    cli.add_argument("--period",type=int,choices=[80,100],default=100,help="声源周期（样点）")
    cli.add_argument("--wrong-noise",action="store_true",help="用元音区估计噪声")
    args=cli.parse_args()
    if args.period!=100 or args.wrong_noise:
        OUT=OUT / ("trial-"+str(args.period)+("-wrong" if args.wrong_noise else ""))
        OUT.mkdir(exist_ok=True)
    else:
        basics()
        array_demo()
    speech(args.period,args.wrong_noise)
