"""Compare a real-clock run with the unpaced baseline, including all minute boundaries."""
import argparse
import json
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
        if b['elapsed_s'] < i*60 or b['elapsed_s']<prev['elapsed_s'] or b['start_utc']!=live[0]['start_utc']:
            raise ValueError("elapsed time or clock discontinuity")
        if not 0<=b["lag_over_10ms"]-prev["lag_over_10ms"]<=b["packets"]-prev["packets"]:
            raise ValueError("invalid late count")
        if b['max_lag_ms']<prev['max_lag_ms']:
            raise ValueError("inconsistent lag")
        prev=b
    return live[-1]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fast',type=Path)
    cli.add_argument('realtime',type=Path)
    cli.add_argument('--seconds',type=int,default=7200)
    cli.add_argument('--partial',action='store_true',help='允许验证尚未结束的日志前缀')
    args=cli.parse_args()
    try:
        v=verify(read(args.fast),read(args.realtime),args.seconds,args.partial)
    except (ValueError,KeyError) as err:
        sys.exit(f"FAIL: {err}")
    print(f"{v['seconds']//60}/{args.seconds//60} min | {v['packets']} packets | {v['frames']} frames | "
          f"error {v['max_abs_error']:.3g} | {v['lag_over_10ms']} late | max lag {v['max_lag_ms']} ms")
