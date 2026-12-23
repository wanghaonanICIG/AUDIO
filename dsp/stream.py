"""流式示例：不补边界、固定预加重、25 ms Hann 窗、10 ms 帧移。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.io import wavfile

FS, L, HOP, NFFT = 16000, 400, 160, 512
ALPHA = 0.97
WINDOW = np.hanning(L + 1)[:-1]  # 周期 Hann
HERE = Path(__file__).resolve().parent


class Stream:
    """每次推入任意长度的一维信号，返回完整帧的绝对起点和复频谱。"""
    def __init__(self):
        self.previous = 0.0
        self.tail = np.empty(0)
        self.next_start = 0

    def push(self, samples):
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("请提供一维有限浮点数")
        if len(x) == 0:
            return []
        emphasized = x.copy()
        emphasized[0] -= ALPHA * self.previous
        emphasized[1:] -= ALPHA * x[:-1]
        self.previous = x[-1]
        buf = np.concatenate((self.tail, emphasized))
        used = 0
        out = []
        while used + L <= len(buf):
            frame = buf[used:used + L] * WINDOW
            out.append((self.next_start, np.fft.rfft(frame, n=NFFT)))
            self.next_start += HOP
            used += HOP
        # 显式复制，避免一个很小的切片持有整个输入包。
        self.tail = buf[used:].copy()
        return out


def reference(raw, offset=0):
    """整段向量化参考。offset 非零时，raw 首样本是上一点。"""
    x = np.asarray(raw, dtype=np.float64)
    if offset == 0:
        x = np.r_[0., x]
    y = x[1:] - ALPHA * x[:-1]
    if len(y) < L:
        return np.empty(0,dtype=np.int64), np.empty((0,NFFT//2+1),dtype=np.complex128)
    frames = np.lib.stride_tricks.sliding_window_view(y, L)[::HOP]
    return offset + HOP*np.arange(len(frames)), np.fft.rfft(frames * WINDOW, n=NFFT)


def blocks(duration):
    rng = np.random.default_rng(20261223)
    fs, clean = wavfile.read(HERE / "clean.wav")
    if fs != FS or clean.dtype != np.int16 or clean.ndim != 1:
        raise ValueError("clean.wav must be mono PCM16 at 16 kHz")
    clean = clean.astype(np.float64) / 32768.
    for sec in range(duration):
        x = clean[(np.arange(FS) + sec*FS) % len(clean)]
        # 每分钟经历安静、加性噪声、静音、低电平、边界脉冲、随机增益。
        mode = (sec // 10) % 6
        if mode == 1:
            x += rng.normal(0, 0.04, FS)
        elif mode == 2:
            x.fill(0.)
        elif mode == 3:
            x *= 0.002
        elif mode == 4:
            x[0], x[-1] = .5, -.3
        elif mode == 5:
            x *= rng.uniform(0.1, 1)
        yield x


def run(seconds, realtime=False, report=None):
    """按绝对样点时刻投递，进程调度落后时不丢包。每秒独立核对跨界帧。"""
    if seconds < 1:
        raise ValueError("seconds must be positive")
    rng = np.random.default_rng(73)
    state = Stream()
    previous = np.empty(0)
    checked = packets = highwater = late = 0
    max_error = max_lag = 0.
    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat(timespec='seconds')
    for sec, x in enumerate(blocks(seconds)):
        # 参考路径从原始波形中取尚未形成完整帧的部分，加一个预加重历史点。
        base = sec * FS
        first = max(0, (base - L)//HOP + 1) * HOP
        raw = np.r_[previous[-(base-first+1):], x] if sec else x
        pos, spectrum = reference(raw, first)
        cursor = hits = 0
        while cursor < FS:
            # 每秒更换一次打包方式，含短于帧移及与帧移互质的长度。
            size = (80, 160, 257, 480, 1024, None)[sec % 6]
            if size is None:
                size = int(rng.integers(1, 961))
            stop = min(cursor + size, FS)
            due = start + (base + stop) / FS
            if realtime:
                spare = due - time.monotonic()
                if spare > 0:
                    time.sleep(spare)
            result = state.push(x[cursor:stop])
            packets += 1
            if realtime:
                lag = time.monotonic() - due
                late += int(lag > .010)
                max_lag = max(max_lag, lag)
            for sample, fft in result:
                if hits >= len(pos) or sample != pos[hits] or sample != checked * HOP:
                    raise AssertionError(f"frame position mismatch at {sample}")
                err = float(np.max(np.abs(fft - spectrum[hits])))
                if not np.isfinite(err) or err > 1e-10:
                    raise AssertionError(f"complex spectrum mismatch at {sample}: {err}")
                max_error = max(max_error, err)
                hits += 1
                checked += 1
            cursor = stop
            highwater = max(highwater, len(state.tail))
            if state.next_start + len(state.tail) != base + cursor or len(state.tail) >= L:
                raise AssertionError("sample accounting mismatch")
        if hits != len(pos):
            raise AssertionError(f"missing frame at second {sec}")
        previous = x
        if (sec+1) % 60 == 0 or sec+1 == seconds:
            elapsed = time.monotonic() - start
            info = dict(start_utc=started, realtime=realtime, seconds=sec+1,
                        elapsed_s=round(elapsed, 4), frames=checked, packets=packets,
                        samples=base+FS, max_buffer=highwater, tail=len(state.tail),
                        max_abs_error=max_error, lag_over_10ms=late if realtime else None,
                        max_lag_ms=round(1000*max_lag, 3) if realtime else None)
            if report:
                with Path(report).open('a', encoding='utf-8') as f:
                    f.write(json.dumps(info)+'\n')
            if (sec+1) % 600 == 0 or sec+1 == seconds:
                print(json.dumps(info), flush=True)
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=int, default=60)
    p.add_argument('--realtime', action='store_true', help='按 16 kHz 的真实时钟投递')
    p.add_argument('--report', type=Path, help='每 60 秒追加一行 JSON')
    args = p.parse_args()
    run(args.seconds, args.realtime, args.report)
