"""Compare a real-clock run with the unpaced baseline, including all minute boundaries."""
import argparse
import json
import math
from pathlib import Path
import sys


def read(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def verify(fast,live,total=7200,partial=False):
    if total<60 or total%60 != 0:
        raise ValueError("use a positive whole number of minutes")
    if len(fast)!=total//60 or not 1<=len(live)<=len(fast):
        raise ValueError("missing, concatenated or extra report rows")
    if not partial and len(fast)!=len(live):
        raise ValueError("incomplete real-time run")
    if any(row['start_utc']!=fast[0]['start_utc'] for row in fast):
        raise ValueError("concatenated baseline reports")
    prev=dict(packets=0,lag_over_10ms=0,max_lag_ms=0,elapsed_s=0)
    for i,(a,b) in enumerate(zip(fast,live),1):
        samples=i*60*16000
        frames=(samples-400)//160+1
        if b['realtime'] is not True or a['realtime'] is not False:
            raise ValueError("report mode mismatch")
        if a['max_lag_ms'] is not None or a['lag_over_10ms'] is not None:
            raise ValueError("unpaced reports have no deadline")
        for k,v in dict(seconds=i*60,samples=samples,frames=frames,tail=samples-frames*160).items():
            if a[k]!=v or b[k]!=v:
                raise ValueError(f"{i} min, {k}: expected {v}, got {a[k]}, {b[k]}")
        for k in ("packets","max_buffer"):
            if a[k]!=b[k]:
                raise ValueError(f"{i} min: {k} differs")
        if not b['tail']<=b["max_buffer"]<400 or not b['packets']>prev['packets']:
            raise ValueError("stream boundary violation")
        if not all(0<=r['max_abs_error']<=1e-10 for r in (a,b)):
            raise ValueError("FFT mismatch")
        if not all(math.isfinite(b[k]) for k in ('elapsed_s','max_lag_ms','lag_over_10ms')):
            raise ValueError("non-finite timing metric")
        if b['elapsed_s'] < i*60 or b['elapsed_s']<prev['elapsed_s'] or b['start_utc']!=live[0]['start_utc']:
            raise ValueError("elapsed time or clock discontinuity")
        if not 0<=b["lag_over_10ms"]-prev["lag_over_10ms"]<=b["packets"]-prev["packets"]:
            raise ValueError("invalid late count")
        if (b['max_lag_ms']<prev['max_lag_ms']
                or b['lag_over_10ms'] and b['max_lag_ms']<10
                or not b['lag_over_10ms'] and b['max_lag_ms']>10):
            raise ValueError("inconsistent lag")
        prev=b
    return live[-1]


def minute_counts(live,minute):
    """累计计数做差，得到指定分钟（从 1 开始）的包数和超时包数。"""
    if not 1<=minute<=len(live):
        raise ValueError(f"minute must be in 1..{len(live)}")
    now=live[minute-1]
    before=live[minute-2] if minute>1 else dict(packets=0,lag_over_10ms=0)
    return now["packets"]-before["packets"], now["lag_over_10ms"]-before["lag_over_10ms"]


def chart(live,output):
    """Read cumulative counters; plot per-minute rate and running maximum separately."""
    import numpy as np
    from diagnostics import plt, RED, GREEN
    minutes=np.arange(1,len(live)+1)
    packets,late=np.array([minute_counts(live,m) for m in minutes]).T
    fraction=100*late/packets
    max_lag=[r["max_lag_ms"] for r in live]
    fig,ax=plt.subplots(2,1,figsize=(9.5,5.4),sharex=True,layout="constrained")
    ax[0].bar(minutes,fraction,width=.85,color=GREEN)
    ax[0].set(ylabel="包占比 / %",xlim=(0,minutes[-1]+1),ylim=(0,max(.1,fraction.max()*1.22)))
    ax[0].set_title("每分钟晚于计划 10 ms 以上的包占比",loc="left")
    ax[1].step(minutes,max_lag,where="post",color=RED,lw=2.5)
    ax[1].set(ylabel="滞后 / ms",xlabel="已运行时间 / min",ylim=(0,max(max_lag)*1.18+.1))
    ax[1].set_title("截至每分钟末尾，出现过的最大滞后",loc="left")
    ax[1].text(.98,.1,f"{max_lag[-1]:.1f} ms",ha="right",transform=ax[1].transAxes,color=RED,fontsize=15)
    for panel,values,c in ((ax[0],fraction,GREEN),(ax[1],max_lag,RED)):
        if max(values)>0:
            idx=np.argmax(values)
            alignment="center" if .15<idx/len(live)<.85 else ("left" if idx/len(live)<.5 else "right")
            panel.annotate(f"第 {idx+1} 分钟", (idx+1,values[idx]), xytext=(0,5),
                           textcoords="offset points", color=c, ha=alignment)
    for a in ax:
        a.set_axisbelow(True)
        a.grid(axis="y",color="#dae3e2",lw=.7)
    fig.savefig(output,dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fast',type=Path)
    cli.add_argument('realtime',type=Path)
    cli.add_argument('--seconds',type=int,default=7200)
    cli.add_argument('--partial',action='store_true',help='允许验证尚未结束的日志前缀')
    cli.add_argument('--plot',type=Path,help='生成逐分钟统计图')
    cli.add_argument('--minute',type=int,action='append',default=[],help='单独查看某一分钟，可重复指定')
    args=cli.parse_args()
    try:
        live=read(args.realtime)
        v=verify(read(args.fast),live,args.seconds,args.partial)
        for minute in args.minute:
            packets,late=minute_counts(live,minute)
            print(f"第 {minute} 分钟 | 超过 10 ms 的包 {late}/{packets} ({100*late/packets:.2f}%)"
                  f" | 截至当时最大滞后 {live[minute-1]['max_lag_ms']} ms")
        if args.plot:
            chart(live,args.plot)
    except (ValueError,KeyError) as err:
        sys.exit(f"FAIL: {err}")
    print(f"{v['seconds']//60}/{args.seconds//60} min | {v['packets']} packets | {v['frames']} frames | "
          f"error {v['max_abs_error']:.3g} | {v['lag_over_10ms']} late "
          f"({100*v['lag_over_10ms']/v['packets']:.3f}%) | max lag {v['max_lag_ms']} ms")
