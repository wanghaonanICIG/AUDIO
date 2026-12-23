"""第 7、13、15、16 讲的附加实验。运行 python dsp/diagnostics.py。"""
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import numpy as np
from scipy import signal
from scipy.io import wavfile

cache = TemporaryDirectory()
os.environ.setdefault("MPLCONFIGDIR", cache.name)
os.environ.setdefault("XDG_CACHE_HOME", cache.name)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
FS = 16000
DARK, GREEN, RED, BLUE, LIGHT = "#193650", "#00766a", "#b74a23", "#355f9d", "#dbe7ed"
plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "sans-serif"], "font.size": 11,
    "text.color": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
    "axes.edgecolor": LIGHT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlecolor": GREEN, "axes.titleweight": "bold", "axes.titlepad": 11,
    "legend.frameon": False, "axes.unicode_minus": False,
})


def save(fig, name):
    fig.savefig(ROOT / (name + ".png"), dpi=160, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def psd():
    """单边估计量相同尺度，对比每帧与平均后的波动。"""
    rng = np.random.default_rng(17)
    sigma = .08
    n = 512
    t = np.arange(100*n)/FS
    x = sigma*rng.standard_normal(t.size) + .03*np.cos(2*np.pi*1000*t)
    f, one = signal.periodogram(x[:n], FS, window="hann", detrend=False)
    _, avg = signal.welch(x, FS, window="hann", nperseg=n, noverlap=0, detrend=False)
    s = x.reshape(-1,n)
    w = signal.windows.hann(n, sym=False)
    weighted = np.sum((s*w)**2,axis=1)/np.sum(w*w)
    df = FS/n
    np.testing.assert_allclose(avg.sum()*df, weighted.mean(), rtol=1e-12)
    np.testing.assert_allclose(one.sum()*df, weighted[0], rtol=1e-12)
    # 不使用直流、奈奎斯特频率和已知单音附近的格点来计算噪声底波动。
    noise = (f >= 1500) & (f < FS/2)
    cv = lambda p: np.std(p[noise])/np.mean(p[noise])
    assert cv(avg) < cv(one)
    floor = 2*sigma**2/FS
    fig, ax = plt.subplots(2,1,figsize=(9.5,5.2),sharex=True,layout="constrained")
    for a,p,c,tag in zip(ax,[one,avg],[RED,GREEN],["单段周期图","100 段平均"]):
        a.plot(f/1000,10*np.log10(p),color=c,lw=1.45)
        a.axhline(10*np.log10(floor),color=BLUE,ls="--",lw=1.4)
        a.set(xlim=(0,8),ylim=(-92,-42),ylabel="PSD / dB re 1²/Hz")
        a.text(.98,.85,tag,transform=a.transAxes,ha="right",color=c,weight="bold",fontsize=13)
    ax[0].set_title("同一条 1 kHz 单音加白噪声，窗长固定为 32 ms",loc="left")
    ax[1].set_xlabel("频率 / kHz")
    ax[1].text(7.8,-78,"虚线：理论单边白噪声底",ha="right",color=BLUE)
    save(fig,"psd")
    print("PSD | relative spread %.3f -> %.3f, weighted power %.7f" %
          (cv(one),cv(avg),avg.sum()*df))


def nlms(r, d, freeze, length=128, rate=.25):
    """u 按从当前到过去的顺序，先计算误差再更新系数。"""
    if len(r)!=len(d) or len(r)!=len(freeze) or length<1:
        raise ValueError("输入长度不符")
    w = np.zeros(length)
    e = np.empty_like(d,dtype=float)
    rows = np.lib.stride_tricks.sliding_window_view(np.pad(r, (length-1,0)),length)
    for i,row in enumerate(rows):
        u = row[::-1]
        e[i] = d[i] - w@u
        if not freeze[i]:
            w += rate*e[i]*u/(1e-6+u@u)
    return e


def aec():
    rng = np.random.default_rng(607)
    fs, pcm = wavfile.read(ROOT/"clean.wav")
    assert fs == FS
    # 随机探测信号保证滤波器充分激励，添加底噪防止收敛到零误差的理想化假象。
    ref = signal.lfilter([1],[1,-.65],rng.normal(0,.044,4*FS))
    near = np.zeros_like(ref)
    near[FS:FS+len(pcm)] = pcm.astype(float)/32768.
    h1,h2 = np.zeros(128),np.zeros(128)
    h1[[16,43,76]] = [.62,.23,-.16]
    h2[[24,54,92]] = [.52,-.22,.19]
    change = 3*FS
    echo = signal.lfilter(h1,[1],ref)
    echo[change:] = signal.lfilter(h2,[1],ref)[change:]
    mic = echo + near + rng.normal(0,.00035,len(ref))
    joint = (np.arange(len(ref)) >= FS) & (np.arange(len(ref)) < 2.8*FS)
    talking = np.zeros_like(near, dtype=bool)
    talking[19200:28800] = True
    talking[32000:41600] = True
    # 只利用预先安排的双讲区间，不偷看目标波形来消除回声。
    baseline = nlms(ref,mic,np.zeros(len(ref),dtype=bool))
    guarded = nlms(ref,mic,joint)
    def score(y):
        return 20*np.log10(np.linalg.norm(near[talking])/np.linalg.norm((y-near)[talking]))
    def erle(y,start,end):
        sl = slice(round(start*FS),round(end*FS))
        return 20*np.log10(np.linalg.norm(echo[sl])/np.linalg.norm(y[sl]))
    assert score(guarded) > score(baseline)
    assert erle(guarded,3.8,4) > erle(guarded,3,3.02)+10
    print("AEC | near SNR %.2f -> %.2f dB | ERLE %.2f -> %.2f dB" %
          (score(baseline),score(guarded),erle(guarded,3,3.02),erle(guarded,3.8,4)))
    fig,ax=plt.subplots(2,1,figsize=(9.5,5.4),layout="constrained",sharex=True)
    t=np.arange(len(ref))/FS
    for a in ax:
        a.axvspan(1,2.8,color="#e0f0ea")
        a.axvline(3,color=DARK,ls="--",lw=1.5)
        a.set_xlim(0,4)
    ax[0].set_title("同一通话的两种更新策略",loc="left")
    ax[0].plot(t,near,color=GREEN,lw=.8)
    ax[0].set(ylabel="近端目标幅度",ylim=(-.38,.52))
    ax[0].text(1.9,.39,"预设双讲区间",ha="center",color=GREEN)
    ax[0].text(3.04,.39,"路径改变",ha="left")
    for y,color,tag in [(baseline,RED,"持续更新"),(guarded,GREEN,"双讲时冻结")]:
        rms=np.mean((y-near).reshape(-1,320)**2,axis=1)**.5
        ax[1].plot(.01+.02*np.arange(len(rms)),20*np.log10(rms),label=tag,color=color,lw=2)
    ax[1].set(xlabel="时间 / s",ylabel="误差 RMS / dBFS",ylim=(-77,0))
    ax[1].legend(loc="upper left",ncol=2)
    save(fig,"aec")
    for name,y in [("mic",mic),("always",baseline),("freeze",guarded)]:
        assert np.abs(y).max()<1
        wavfile.write(ROOT/(name+".wav"),FS,np.round(y*32767).astype("<i2"))


def vad_boundaries(level, high, low, off, duration_ms):
    """在 16 kHz 示例上记录合并前的候选区间，时间单位为毫秒。"""
    start = None
    count = 0
    spans = []
    for i in range(20, len(level)):  # 起点在 200 ms 之前的帧不参与判决
        end = 10*i + 25
        if start is None:
            count = count+1 if level[i] > high else 0
            if count == 3:
                start = end-150
                count = 0
        else:
            count = count+1 if level[i] < low else 0
            if count == off:
                spans.append((start, end))
                start, count = None, 0
    if start is not None:
        spans.append((start, duration_ms))
    return spans


def vad():
    fs, x = wavfile.read(ROOT/"noisy.wav")
    assert fs == FS
    frames = np.lib.stride_tricks.sliding_window_view(x/32768., 400)[::160]
    level = 10*np.log10(np.maximum(1e-10, np.mean(frames**2, axis=1)))
    # [0, 200) ms 可以容纳 18 个完整帧。第 18、19 帧跨过分界。
    background = np.median(level[:18])
    high, low = background + 2, background + 1
    duration = len(x)//16
    assert not vad_boundaries(level, background+6, background+3, 20, duration)
    assert np.count_nonzero(level[20:] > high) == 110
    slow = vad_boundaries(level, high, low, 20, duration)
    fast = vad_boundaries(level, high, low, 10, duration)
    assert slow == [(115, 985), (915, 1800)]
    assert fast == [(115, 885), (915, 1705)]
    fig, (top, zoom) = plt.subplots(2, 1, figsize=(9.5, 5.6), layout="constrained")
    top.set_title("同一段加噪录音，先找出两处高于门限的区域", loc="left")
    top.axvspan(0, 200, color=LIGHT)
    top.axvspan(750, 1100, color="#fbecdd")
    top.plot(10*np.arange(len(level))+12.5, level, color=DARK, lw=1.6)
    top.axhline(high, color=GREEN, ls="--", label="开门线   B + 2 dB")
    top.axhline(low, color=RED, ls=":", lw=2, label="关门线   B + 1 dB")
    top.set(xlim=(0, duration), ylim=(-23, -15.3), ylabel="帧电平 / dBFS", xticks=np.arange(0,1801,200))
    top.text(100, -16.45, "估噪", ha="center")
    top.text(925, -18.5, "下图放大", ha="center", color=RED)
    top.legend(loc="upper right", ncol=2)
    zoom.set_title("放大停顿处，比较两次开门得到的区间", loc="left")
    zoom.set(xlim=(750, 1100), ylim=(-.6, 4.1), xlabel="时间 / ms", yticks=[2.8, .6],
             yticklabels=["20 帧关门", "10 帧关门"])
    zoom.set_axisbelow(True)
    zoom.grid(axis="x", color=LIGHT)
    for y, spans in ((2.8, slow), (.6, fast)):
        a, b = spans[0][1], spans[1][0]
        zoom.barh(y+.29, a-750, left=750, height=.48, color=GREEN)
        zoom.barh(y-.29, 1100-b, left=b, height=.48, color=BLUE)
        zoom.text(a-5, y+.29, f"第一段到 {a}", ha="right", va="center", color="white")
        zoom.text(b+5, y-.29, f"第二段从 {b} 开始", ha="left", va="center", color="white")
        zoom.vlines([a,b], y-.56, y+.87, color=RED, ls="--")
        zoom.annotate("", xy=(a, y+.76), xytext=(b, y+.76), arrowprops=dict(arrowstyle="<->", color=RED))
        zoom.text(max(a,b)+5, y+.76, ("重叠" if a>b else "间隔")+f" {abs(a-b)} ms", va="center", color=RED)
    save(fig, "vad-intervals")


def framing():
    fig,ax=plt.subplots(figsize=(9.8,4.3))
    ax.set(xlim=(-110,1090),ylim=(-.4,5.3))
    ax.set_axis_off()
    ax.set_title("输入按 20 ms 分包，特征按 10 ms 前进",loc="left")
    def bar(x,y,length,text,color):
        ax.add_patch(FancyBboxPatch((x,y),length,.52,boxstyle="round,pad=0.02,rounding_size=.08",
                                     linewidth=0,facecolor=color))
        ax.text(x+length/2,y+.26,text,ha="center",va="center",color="white")
    for i in range(7):
        x=i*160
        ax.plot([x,x],[0,4.65],color=LIGHT,ls="--",zorder=0)
        ax.text(x,4.87,str(x),ha="center",va="center")
    ax.text(-33,4.87,"样本",ha="right",va="center")
    for i in range(3):
        bar(i*320+2,4,316,f"包 {i+1}    320 点",DARK)
    for j,col in enumerate([GREEN,GREEN,RED,RED]):
        y=3.08-j*.74
        bar(j*160,y,400,f"帧 {j+1}   [{j*160}, {j*160+400})",col)
        ax.text(j*160+420,y+.26,f"包 {2+j//2} 到齐后输出",color=col,va="center",fontsize=10)
    ax.annotate("",xy=(960,.28),xytext=(640,.28),arrowprops=dict(arrowstyle="<->",color=BLUE))
    ax.text(800,-.04,"下次保留 320 点",ha="center",color=BLUE)
    save(fig,"framing")


if __name__=="__main__":
    psd()
    vad()
    aec()
    framing()
