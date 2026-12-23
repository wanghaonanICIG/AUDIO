"""时频掩码对照实验。执行 python dsp/masks.py，输出到 dsp/masks/。

目标、干扰均已知，用于解释神经网络的训练目标与相位限制。
这里没有训练模型，也不把理想掩码当作实际的盲分离性能。
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import signal as sig
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
OUT = HERE / "masks"
FS = 16000
TF = dict(fs=FS, window="hann", nperseg=400, noverlap=240, nfft=512)


def interferer(target):
    """让滑音的基频穿过目标的 160 Hz，再把两者的整段能量配平。"""
    t = np.arange(len(target)) / FS
    duration = len(target) / FS
    # 0.45、1.35 秒时基频为 160 Hz。对频率积分得到连续相位。
    f0 = 160 - 50 * np.cos(2 * np.pi * t / duration)
    phase = 2 * np.pi * np.cumsum(f0) / FS
    voice = sum(np.sin(k * phase + 0.4 * k) / np.sqrt(k) for k in range(1, 13))
    voice *= sig.windows.tukey(len(voice), alpha=0.12)
    return voice * (np.linalg.norm(target) / np.linalg.norm(voice))


def si_sdr(target, estimate):
    """整段去均值的 SI-SDR，单位 dB。输入须时间对齐、等长。"""
    s = np.asarray(target, dtype=float)
    x = np.asarray(estimate, dtype=float)
    if s.ndim != 1 or x.shape != s.shape or not s.size:
        raise ValueError("需要等长非空单声道数据")
    if not (np.isfinite(s).all() and np.isfinite(x).all()):
        raise ValueError("音频中存在非有限值")
    if np.ptp(s) == 0 or np.ptp(x) == 0:
        raise ValueError("常量信号去均值后无能量，SI-SDR 未定义")
    s = s - s.mean()
    x = x - x.mean()
    # 用投影抵消整段的固定增益差，保留其余误差。
    projection = (x @ s) / (s @ s) * s
    residual = x - projection
    p = projection @ projection
    e = residual @ residual
    if p == 0:
        return -np.inf
    if e == 0:
        return np.inf
    return 10 * np.log10(p / e)


def oracle_masks(S, V, Y):
    """输入目标 S、干扰 V、混合 Y 的复数 STFT，均为频率 × 时间。"""
    s, v = np.abs(S), np.abs(V)
    joint = np.hypot(s, v)
    # 0/0 时设为 0。若 S 和 V 恰好完全抵消，有限乘法掩码无法还原 S。
    ibm = (s > v).astype(float)
    irm = np.divide(s, joint, out=np.zeros_like(s), where=joint > 0)
    iam = np.divide(s, np.abs(Y), out=np.zeros_like(s), where=Y != 0)
    crm = np.divide(S, Y, out=np.zeros_like(Y), where=Y != 0)
    return {"ibm": ibm, "irm": irm, "iam": iam, "crm": crm}


def check_examples():
    # 对照正文中的复平面例子，以及抵消、静音两种特殊情况。
    S = np.array([3, 2, 0], dtype=complex)
    V = np.array([-2 + 2j, -2, 0])
    masks = oracle_masks(S, V, S + V)
    assert np.allclose([m[0] for m in masks.values()],
                       [1, 3 / np.sqrt(17), 3 / np.sqrt(5), 0.6 - 1.2j])
    assert np.allclose(masks["crm"] * (S + V), [3, 0, 0])
    assert all(np.isfinite(m).all() for m in masks.values())

    # 两个互相正交、能量相等的信号。噪声幅度减半后应得到 6.02 dB。
    a = np.array([1., -1., 0., 0.])
    b = np.roll(a, 2)
    assert np.isclose(si_sdr(a, a + b), 0.)
    assert np.isclose(si_sdr(a, 2 * a + b + 7), 20 * np.log10(2))
    assert si_sdr(a, a) == np.inf and si_sdr(a, b) == -np.inf


def main():
    check_examples()
    fs, pcm = wavfile.read(HERE / "clean.wav")
    if fs != FS or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("请先运行 python dsp/demo.py，使用原始的单声道 16 kHz PCM16 音频")
    s = pcm.astype(float) / 32768
    v = interferer(s)
    y = s + v
    assert np.isclose(s @ s, v @ v)
    f, t, Y = sig.stft(y, **TF)
    S = sig.stft(s, **TF)[2]
    V = sig.stft(v, **TF)[2]
    assert np.allclose(S + V, Y)
    masks = oracle_masks(S, V, Y)
    signals = {"mix": y}
    for key, M in masks.items():
        signals[key] = sig.istft(M * Y, **TF)[1][:len(s)]
    assert np.allclose(np.abs(masks["iam"] * Y), np.abs(S), atol=1e-12)
    max_error = np.max(np.abs(signals["crm"] - s))
    assert max_error < 1e-10

    OUT.mkdir(exist_ok=True)
    scores = {}
    for key, x in signals.items():
        assert x.shape == s.shape and np.max(np.abs(x)) <= 32767 / 32768
        # 浮点算分，16 位 WAV 只作试听。各文件沿用相同缩放。
        wavfile.write(OUT / f"{key}.wav", FS, np.rint(32768 * x).astype("<i2"))
        if key != "crm":
            scores[key] = si_sdr(s, x)
            print(f"{key:>3s}    SI-SDR = {scores[key]:.2f} dB")
    print(f"crm    max |error| = {max_error:.3g}")
    assert np.array_equal(wavfile.read(OUT / "crm.wav")[1], pcm)

    with TemporaryDirectory() as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("XDG_CACHE_HOME", cache)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "font.family": ["Noto Sans CJK JP", "sans-serif"], "font.size": 12,
            "text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.edgecolor": "#a6bdc8", "xtick.color": INK, "ytick.color": INK,
            "axes.unicode_minus": False, "axes.titlepad": 12,
        })
        phase_plot(plt)
        comparison_plot(plt, t, f, Y, masks, scores)


INK, TEAL, RED, BLUE = "#183951", "#00786c", "#bf4c20", "#375fa1"


def phase_plot(plt):
    from matplotlib.patches import Arc
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax in (a, b):
        ax.set(aspect="equal", xlim=(-.35, 3.73), ylim=(-.35, 3.6),
               xlabel="实部", ylabel="虚部", xticks=range(4), yticks=range(4))
        ax.grid(color="#d5e0e5", lw=.7)
        ax.set_axisbelow(True)

    def vector(ax, x, y, color, origin=(0, 0)):
        ax.annotate("", (x, y), origin,
                    arrowprops=dict(arrowstyle="-|>", lw=3, color=color,
                                    shrinkA=0, shrinkB=0, mutation_scale=18))

    a.set_title("相加｜两支箭头首尾相接")
    vector(a, 3, 0, TEAL)
    vector(a, 1, 2, RED, (3, 0))
    vector(a, 1, 2, BLUE)
    a.text(.36, 2.42, "混合  Y = 1 + 2j", color=BLUE, weight="bold")
    a.text(1.8, 1.5, "干扰 V\n−2 + 2j", color=RED)
    a.text(.28, .19, "目标 S = 3", color=TEAL, weight="bold")

    b.set_title("还原｜找对长度，还要找对方向")
    b.add_patch(Arc((0, 0), 6, 6, theta1=0, theta2=np.degrees(np.arctan(2)),
                    color=TEAL, ls="--", lw=1.8))
    vector(b, 3 / np.sqrt(5), 6 / np.sqrt(5), RED)
    vector(b, 1, 2, BLUE)
    vector(b, 3, 0, TEAL)
    b.text(.13, 3.04, "只改幅度，仍指向混合方向",
           color=RED, weight="bold")
    b.text(.32, 1.17, "Y", color=BLUE, weight="bold")
    b.text(1.35, 1.13, "再顺时针转\n约 63.4°", color=TEAL)
    b.text(.74, .19, "复数掩码还原 S", color=TEAL, weight="bold")
    fig.savefig(OUT / "phase.png", dpi=145, facecolor="white")
    plt.close(fig)


def comparison_plot(plt, t, f, Y, masks, scores):
    from matplotlib.colors import LinearSegmentedColormap
    fig, axes = plt.subplots(4, 1, figsize=(10, 9.5), layout="constrained")
    # 聚焦 0–1.6 kHz，让水平的目标谐波和弯曲的滑音分开可见。
    band = f <= 1600
    positions = [0.45, 1.35]
    for ax, name in zip(axes[:3], ("mix", "ibm", "irm")):
        if name == "mix":
            Z = 20 * np.log10(np.maximum(np.abs(Y[band]), 1e-8))
            img = ax.pcolormesh(t, f[band], Z, shading="auto", cmap="magma",
                                vmin=-75, vmax=-25)
            ax.set_title("混合声谱｜横线为目标，弯线为干扰", loc="left")
            fig.colorbar(img, ax=ax, label="幅度 / dB")
        else:
            cmap = LinearSegmentedColormap.from_list("mask", ["#f3f7f9", "#00867b", INK])
            img = ax.pcolormesh(t, f[band], masks[name][band], shading="auto",
                                cmap=cmap, vmin=0, vmax=1)
            label = "二值掩码 IBM｜只留或删" if name == "ibm" else "比率掩码 IRM｜可以保留一部分"
            ax.set_title(label, loc="left")
            fig.colorbar(img, ax=ax, label="增益", ticks=[0, .5, 1])
        for time in positions:
            ax.axvline(time, color="white" if name == "mix" else RED, ls="--", lw=1.2)
        ax.set(ylabel="频率 / Hz", xlim=(0, 1.8), ylim=(0, 1600), xticks=np.arange(0, 1.81, .3))
    axes[2].set_xlabel("时间 / s")
    ax = axes[3]
    ax.set_title("整段 SI-SDR｜保留混合相位的三种掩码", loc="left")
    labels = ["混合输入", "二值 IBM", "比率 IRM", "目标幅度 IAM"]
    bars = ax.barh(labels, list(scores.values()), color=["#8da5b0", BLUE, TEAL, RED], height=.6)
    ax.bar_label(bars, fmt="%.2f dB", padding=5)
    ax.invert_yaxis()
    ax.set_xlim(min(-.5, min(scores.values()) - 2.5), max(scores.values()) + 3.5)
    ax.axvline(0, lw=1, color=INK)
    ax.set_xlabel("SI-SDR / dB")
    fig.savefig(OUT / "comparison.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
