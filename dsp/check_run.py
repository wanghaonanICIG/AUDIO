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
        if not b['realtime'] or a['realtime']:
            raise ValueError("report mode mismatch")
        for k,v in dict(seconds=i*60,samples=samples,frames=frames,tail=samples-frames*160).items():
            if a[k]!=v or b[k]!=v:
                raise ValueError(f"{i} min, {k}: expected {v}, got {a[k]}, {b[k]}")
        for k in ("packets","max_buffer"):
            if a[k]!=b[k]:
                raise ValueError(f"{i} min: {k} differs")
        if not 0<=b["max_buffer"]<400 or not b['packets']>prev['packets']:
            raise ValueError("stream boundary violation")
        if not all(0<=r['max_abs_error']<=1e-10 for r in (a,b)):
            raise ValueError("FFT mismatch")
        if not all(math.isfinite(b[k]) for k in ('elapsed_s','max_lag_ms','lag_over_10ms')):
            raise ValueError("non-finite timing metric")
        if b['elapsed_s'] < i*60 or b['elapsed_s']<prev['elapsed_s'] or b['start_utc']!=live[0]['start_utc']:
            raise ValueError("elapsed time or clock discontinuity")
        if not 0<=b["lag_over_10ms"]-prev["lag_over_10ms"]<=b["packets"]-prev["packets"]:
            raise ValueError("invalid late count")
        if b['max_lag_ms']<prev['max_lag_ms']:
            raise ValueError("inconsistent lag")
        prev=b
    return live[-1]


def chart(live,output):
    """Read cumulative counters; plot per-minute rate and running maximum separately."""
    import numpy as np
    from diagnostics import plt, RED, GREEN
    minutes=np.arange(1,len(live)+1)
    packets=np.diff([0]+[r["packets"] for r in live])
    late=np.diff([0]+[r["lag_over_10ms"] for r in live])
    fraction=100*late/packets
    max_lag=[r["max_lag_ms"] for r in live]
    fig,ax=plt.subplots(2,1,figsize=(9.5,5.4),sharex=True,layout="constrained")
    ax[0].bar(minutes,fraction,width=.85,color=GREEN)
    ax[0].set(ylabel="包占比 / %",xlim=(0,minutes[-1]+1))
    ax[0].set_title("每分钟晚于计划 10 ms 以上的包占比",loc="left")
    ax[1].step(minutes,max_lag,where="post",color=RED,lw=2.5)
    ax[1].set(ylabel="滞后 / ms",xlabel="已运行时间 / min",ylim=(0,max(max_lag)*1.18+.1))
    ax[1].set_title("截至每分钟末尾，出现过的最大滞后",loc="left")
    ax[1].text(.98,.1,f"{max_lag[-1]:.1f} ms",ha="right",transform=ax[1].transAxes,color=RED,fontsize=15)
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
    args=cli.parse_args()
    try:
        live=read(args.realtime)
        v=verify(read(args.fast),live,args.seconds,args.partial)
        if args.plot:
            chart(live,args.plot)
    except (ValueError,KeyError) as err:
        sys.exit(f"FAIL: {err}")
    print(f"{v['seconds']//60}/{args.seconds//60} min | {v['packets']} packets | {v['frames']} frames | "
          f"error {v['max_abs_error']:.3g} | {v['lag_over_10ms']} late | max lag {v['max_lag_ms']} ms")
