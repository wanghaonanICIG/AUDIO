"""声音实验室。执行 python lab.py 在当前目录生成一组 WAV 与对应图版。"""
from pathlib import Path
import os,io,wave,base64
import numpy as np
from scipy import signal
os.environ.setdefault("MPLCONFIGDIR",str(Path.cwd().parent/"scratch"/"mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#cad4d2","text.color":"#12334a","xtick.color":"#466577","ytick.color":"#466577","axes.labelcolor":"#12334a"})
fs=16000
t=np.arange(2*fs)/fs
def tone(hz):
    return np.sin(2*np.pi*hz*t)
def rms(x):
    return np.sqrt(np.mean(x*x))
def wav(x):
    # 各组共享增益，避免分别归一化掩盖音量差异。
    assert max(abs(x))<1
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setparams((1,2,fs,0,'NONE',''))
        w.writeframes(np.round(x*32767).astype('<i2').tobytes())
    return f.getvalue()
def cases():
    a=tone(220)
    yield 1,'音量与音高','波峰变高，周期会变短吗？','前两条的峰间隔都是约四点五五毫秒。第二条振幅翻倍，电平升高约六分贝。第三条的峰间隔缩短了一半，音高升了一个八度。听感上的响度还会受频率和播放设备影响。','波形',[('原声 220 Hz',.12*a),('振幅加倍',.24*a),('频率加倍',.12*tone(440))]
    x=sum(tone(140*k)/k for k in range(1,16))
    y=x-tone(140)
    yield 1,'消失的基频','删掉最低的一根谱线，还能听出原来的音高吗？','乙保留了二百八十、四百二十、五百六十赫兹等成分。相邻谐波的间隔仍是一百四十赫兹。许多人仍能听出相似的音高，音色却变薄。丙只有二百八十赫兹一根主谱线，可作对照。','频谱',[('完整谐波',x*.15),('移除基频',y*.15),('仅第二谐波',.15*tone(280))]
    x=signal.chirp(t,180,t[-1],3650)
    yield 1,'采样率的边界','一支不断升高的哨音，为什么会突然掉头？','原始信号从一百八十赫兹扫到三千六百五十赫兹。乙每四点取一点，降到每秒四千点，再插值回放。高于两千赫兹的部分折返。丙先做抗混叠滤波，越过边界的声音逐渐消失。三份文件都用相同采样率播放。','声谱',[('原始扫频',x*.14),('直接抽取',signal.resample_poly(x[::4],4,1)*.14),('滤波再抽取',signal.resample_poly(signal.resample_poly(x,1,4),4,1)*.14)]
    yield 2,'削波留下的指纹','只把波峰截平，为什么音色也粗糙了？','乙把正负两端同时截掉，周期仍在，频谱里却多出一排奇次谐波。丙把乙的音量减半，原有谐波一起变弱，相对位置依然保留。减小回放增益无法复原已经丢失的波峰。','频谱',[('干净正弦',.2*a),('峰值截平',np.clip(.6*a,-.2,.2)),('截平后减半',np.clip(.6*a,-.2,.2)*.5)]
    x=(tone(500)+tone(560))*.1
    yield 2,'窗长和两根谱线','同一段双音，短窗和长窗看到的峰有几个？','三行分别截取开头八、三十二和一百二十八毫秒，加汉宁窗后补零到相同点数。短窗把两个分量糊成一团，长窗逐渐分开。这里只改变观察方法，所以三行共用同一段音频。','窗',[('8 ms',x),('32 ms',x),('128 ms',x)]
    rng=np.random.default_rng(39)
    x=.12*(tone(240)+.5*tone(480)+.3*tone(720))*(.55+.45*tone(3))
    z=rng.normal(size=len(x))
    yield 3,'信噪比与数据增强','同一段起伏的声音叠上多少噪声才会难辨？','按整段均方根配比。二十分贝时噪声幅度约为信号的十分之一，零分贝时两者平均功率相当。即使整段信噪比固定，弱音部分也更容易被盖住。用这段合成声理解加噪，不能把它的可辨性当作真实口令的识别率。','声谱',[(f'{db} dB',x+z*rms(x)/rms(z)*10**(-db/20)) for db in (20,10,0)]
    x=.18*a*np.sin(np.pi*np.clip((t-.3)/.55,0,1))**2
    yield 4,'切段与时间戳','检测器开始得晚一点，截掉了多少信息？','用一段带渐起渐落的单音代替音节。乙在零点五秒开门，前两百毫秒被切掉。丙保留触发前的两百毫秒。真实系统可用环形缓冲保留这段历史，代价是多存一小段声音。','包络',[('完整事件',x),('迟开门',x*(t>=.5)),('带预留',x*(t>=.3))]
    x=.18*signal.chirp(t,300,.12,1500)*np.sin(np.pi*np.clip((t-.18)/.12,0,1))**2
    yield 5,'回声和尾音','能数清几次反射？','乙在直达声之后二百八十毫秒加入一次幅度减半的副本。丙叠加多次逐渐变弱的延迟副本。这里刻意拉大延时，方便听辨。真实房间的反射更密集，还会随频率衰减。','包络',[('直达声',x),('单次反射',x+.5*np.roll(x,4480)),('多次反射',sum(.65**k*np.roll(x,2680*k) for k in range(10)))]
    def vowel(f0,formants):
        out=np.zeros_like(t)
        for h in range(1,4000//f0):
            amp=sum(np.exp(-.5*((h*f0-f)/95)**2) for f in formants)
            out+=amp*tone(h*f0)
        return .065*out/rms(out)
    yield 6,'基频与共振峰分家','保持一组共鸣频带，换掉激励的周期，会改变什么？','甲乙用相同的三个共鸣中心，分别用一百二十和一百八十赫兹的谐波采样。乙丙保持声源周期，改变前两个共鸣中心。比较谱线间距和成组高峰的位置。这是简化的元音模型，听起来会带有电子音。','频谱',[('低音 A',vowel(120,[750,1200,2500])),('高音 A',vowel(180,[750,1200,2500])),('高音 I',vowel(180,[300,2250,2900]))]
    x=.21*a*(.55+.45*tone(2))
    yield 7,'粗量化与细量化','把幅度写在越来越粗的刻度上，弱音先发生什么变化？','本例按固定间距四舍五入，越小的振幅越容易落在零上。听粗量化在弱音处的断续感。它用于说明离散近似的代价，和正文中对多维特征逐级量化的神经编解码器有区别。','波形',[(f'步长 1/{k}',np.round(x*k)/k) for k in (128,32,8)]
def render(mode,pairs):
    fig,axes=plt.subplots(3,1,figsize=(7.6,4.4),layout='constrained')
    for i,(ax,(name,x)) in enumerate(zip(axes,pairs)):
        col=['#116f77','#cb512c','#365ea2'][i]
        ax.set_ylabel(name,fontsize=10)
        if mode=='声谱':
            f,u,z=signal.stft(x,fs,nperseg=512,noverlap=448)
            ax.imshow(20*np.log10(abs(z[:129])+1e-7),origin='lower',aspect='auto',extent=(0,2,0,4000),vmin=-72,vmax=-15,cmap='magma')
            label='时间 / s      纵轴为频率 / Hz'
        elif mode in ['窗','频谱']:
            n=[128,512,2048][i] if mode=='窗' else len(x)
            w=np.hanning(n)
            y=abs(np.fft.rfft(x[:n]*w,fs*2))*2/w.sum()
            ax.plot(np.arange(len(y))*.5,20*np.log10(y+1e-8),color=col,lw=1)
            ax.set(xlim=(200,850) if mode=='窗' else (0,4000),ylim=(-75,0))
            label='频率 / Hz      纵轴为幅度 / dBFS'
        else:
            n=360 if mode=='波形' else len(x)
            ax.plot(t[:n]*1000,x[:n],color=col,lw=1.4)
            ax.set(xlim=(0,1000*n/fs),ylim=(-.29,.29))
            label='时间 / ms      纵轴为归一化幅度'
        ax.tick_params(labelsize=9)
        if i<2:ax.tick_params(labelbottom=False)
    ax.set_xlabel(label)
    f=io.BytesIO()
    fig.savefig(f,format='png',dpi=165)
    plt.close(fig)
    return f.getvalue()
if __name__=='__main__':
    dest=Path('signals')
    dest.mkdir(exist_ok=True)
    for j,(_,title,q,ex,m,pairs) in enumerate(cases(),1):
        (dest/f'{j:02}.png').write_bytes(render(m,pairs))
        for i,(name,x) in enumerate(pairs):
            if m=='窗' and i:continue
            (dest/f'{j:02}-{i+1}.wav').write_bytes(wav(x))
        print(j,title)
