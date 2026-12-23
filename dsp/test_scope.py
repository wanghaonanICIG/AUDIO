"""在仓库根目录运行 python dsp/test_scope.py。依赖 NumPy、Playwright 和 Chromium。"""
import math
from pathlib import Path
import shutil
import struct
import time
import wave

import numpy as np
from playwright.sync_api import sync_playwright


HERE = Path(__file__).resolve().parent


def make_wav(values, fs, bits, floating=False, extensible=False):
    """生成含 JUNK 填充块的单声道或交错双声道测试 WAV。"""
    a = np.asarray(values)
    channels = a.shape[1] if a.ndim == 2 else 1
    align = channels * bits // 8
    tag = 3 if floating else 1
    fmt = struct.pack("<HHIIHH", 65534 if extensible else tag,
                      channels, fs, fs * align, align, bits)
    if extensible:
        fmt += struct.pack("<HHII", 22, bits, 1 if channels == 1 else 3, tag)
        fmt += bytes.fromhex("00001000800000aa00389b71")
    if floating:
        samples = a.astype("<f4").tobytes()
    elif bits == 8:
        samples = np.clip(np.rint(a * 128) + 128, 0, 255).astype("u1").tobytes()
    else:
        scale = 1 << (bits - 1)
        v = np.clip(np.rint(a * scale), -scale, scale - 1)
        if bits == 24:
            samples = v.astype("<i4").view("u1").reshape(-1, 4)[:, :3].tobytes()
        else:
            samples = v.astype(f"<i{bits // 8}").tobytes()

    def chunk(key, data):
        return key + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)

    return chunk(b"RIFF", b"WAVE" + chunk(b"JUNK", b"abc") +
                 chunk(b"fmt ", fmt) + chunk(b"data", samples))


def wait_ready(tab):
    tab.locator("body[data-ready=true]").wait_for()


def wait_for(tab, condition):
    """Avoid wait_for_function's in-page eval under the standalone page CSP."""
    deadline = time.monotonic() + 8
    while not tab.evaluate(condition):
        if time.monotonic() > deadline:
            raise AssertionError(f"Timed out waiting for {condition}")
        tab.wait_for_timeout(25)


def load(tab, name, buf):
    tab.set_input_files("#file", {"name": name, "mimeType": "audio/wav", "buffer": buf})
    tab.get_by_text(name, exact=True).wait_for()
    wait_ready(tab)


def check_spectrum(tab, clean, fs, ms):
    tab.select_option("#window", str(ms))
    wait_ready(tab)
    n = round(ms * fs / 1000)
    nfft = 1 << (n - 1).bit_length()
    start = fs // 2 - n // 2
    h = np.hanning(n + 1)[:-1]
    mag = np.abs(np.fft.rfft(clean[start:start + n] * h, nfft)) / h.sum()
    mag[1:-1] *= 2
    spec = tab.evaluate("Array.from(analyze.frame(sampleAt(step)).magnitude)")
    np.testing.assert_allclose(spec, mag, atol=2e-12)
    k = np.argmax(mag[:int(nfft * 4000 / fs) + 1])
    assert abs(float(tab.inner_text("#peak").split()[0]) - k * fs / nfft) <= .051
    assert tab.inner_text("#pitch") == "160.0 Hz"
    assert f"{nfft} 点 FFT" in tab.inner_text("#params")


def check_vad(tab):
    """Check both demonstration tracks, frame timing and segment boundaries."""
    def set_slider(key, value):
        tab.locator("#"+key).evaluate(
            "(input,v)=>{input.value=v;input.dispatchEvent(new Event('input'))}", value)

    tab.click("#vad > summary")
    tab.wait_for_selector("#vadSource:not(:empty)")
    assert tab.inner_text("#vadBase") == "−100.00 dBFS"
    assert tab.inner_text("#vadIntervals") == "[0.095, 1.800) s"
    assert "末尾未确认关门" in tab.inner_text("#vadAdvice")
    assert tab.evaluate("vadData.tests[0].start") == 3200
    assert "超过开门线 122 帧" in tab.inner_text("#vadFrames")
    before = tab.evaluate("[fs,step,data.title,analyze.n,x[8000],el('channel').value]")
    tab.click('[data-vad="noisy"]')
    assert tab.evaluate("[fs,step,data.title,analyze.n,x[8000],el('channel').value]") == before
    with wave.open(str(HERE / 'noisy.wav')) as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2") / 32768
    clean_frames = np.lib.stride_tricks.sliding_window_view(samples,400)[::160]
    expected = 10*np.log10(np.mean(clean_frames**2, axis=1))
    np.testing.assert_allclose(tab.evaluate('vadData.frames.map(f=>f.level)'), expected, atol=1e-10)
    assert math.isclose(tab.evaluate('vadData.background'), np.median(expected[:18]))
    assert (tab.inner_text("#vadBase"),tab.inner_text("#vadMax"),
            tab.inner_text("#vadHigh"),tab.inner_text("#vadLow")) == (
                "−21.85 dBFS", "−17.06 dBFS", "−15.85 dBFS", "−18.85 dBFS")
    assert "178 帧 · 估噪 18 帧 · 判决 158 帧 · 超过开门线 0 帧" in tab.inner_text("#vadFrames")
    assert "漏掉" in tab.inner_text("#vadAdvice")
    assert tab.inner_text("#vadIntervals") == ""
    tab.click('#vadLower')
    assert tab.inner_text("#vadIntervals").split(" s")[:2] == [
        "[0.115, 0.885)", "\u3000[0.915, 1.705)"]
    assert "超过开门线 110 帧" in tab.inner_text("#vadFrames")
    for width in (320, 375, 768, 1280):
        tab.set_viewport_size({"width": width, "height": 860})
        assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")
    tab.click('[data-vad="clean"]')
    assert tab.inner_text("#vadCount") == "开门 2 次 · 保留 1 段"
    assert tab.inner_text("#vadIntervals") == "[0.095, 1.715) s"
    set_slider("preRoll", 0)
    assert tab.inner_text("#vadIntervals") == "[0.245, 0.915) s\u3000[1.025, 1.715) s"
    set_slider("minOn", 1)
    assert tab.inner_text("#vadIntervals").startswith("[0.225,")
    set_slider("preRoll", 300)
    assert tab.inner_text("#vadIntervals").startswith("[0.000,")
    set_slider("minOff", 20)
    assert tab.inner_text("#vadIntervals") == "[0.000, 1.800) s"
    set_slider("closeDb", 9)
    assert tab.input_value('#openDb') == '10'
    set_slider("openDb", 1)
    assert tab.input_value('#closeDb') == '0'
    tab.click('#vadReset')
    assert tab.inner_text("#vadIntervals") == "[0.095, 1.800) s"
    # A frame exactly on either threshold breaks the current confirmation count.
    ranges = tab.evaluate("""()=>{
      const levels=[7,7,6,7,7,7,2,3,2,2,7,7,7,2];
      return gate({rate:1000,background:-30,size:360,
        tests:levels.map((v,i)=>({level:-30+v,end:225+i*10}))},
        {openDb:6,closeDb:3,minOn:3,minOff:2,preRoll:0}).ranges
    }""")
    assert ranges == [[275,315],[345,360]]
    for n, expected in ((1500,'不足 200 ms'),(1740,'不足一个完整'),(2400,'数字零')):
        load(tab, f"零电平{n}.wav", make_wav(np.zeros(n), 8000, 16))
        assert expected in tab.inner_text("#vadAdvice")
        assert f"零电平{n}.wav" in tab.inner_text("#vadSource")
        assert tab.inner_text("#vadIntervals") == ""
    tab.click('[data-vad="noisy"]')
    assert "加噪" in tab.inner_text("#vadSource")
    assert "零电平2400.wav" in tab.inner_text("#filename")
    tab.click('[data-vad="current"]')
    assert "数字零" in tab.inner_text("#vadAdvice")
    tab.click('#demo')
    wait_ready(tab)


def test_scope():
    errors, requests = [], []
    with sync_playwright() as api:
        options = {"executable_path": shutil.which("chromium")} if shutil.which("chromium") else {}
        browser = api.chromium.launch(**options)
        tab = browser.new_page(viewport={"width": 1180, "height": 880}, offline=True)
        tab.on("pageerror", lambda exc: errors.append(str(exc)))
        tab.on("request", lambda req: requests.append(req.url))
        tab.set_content((HERE / "scope.html").read_text(encoding="utf-8"))
        wait_ready(tab)
        # The generated example needs to match the tutorial waveform, sample for sample.
        with wave.open(str(HERE / "clean.wav")) as f:
            fs = f.getframerate()
            clean = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2") / 32768.
        np.testing.assert_array_equal(tab.evaluate("Array.from(x)"), clean)
        assert tab.inner_text("#interval") == "0.4875 s – 0.5125 s"
        for ms in (10, 25, 40, 50, 80, 25):
            check_spectrum(tab, clean, fs, ms)
        for value in ("2000", "all", "4000"):
            tab.select_option("#band", value)
            wait_ready(tab)
            assert tab.evaluate("upperHz") == (8000 if value == "all" else int(value))
        # Plot cursor reads FFT bin 32 in the 512-point spectrum and follows
        # the same physical frequency (not the same index) after a window change.
        px = tab.evaluate("probeGeometry.left + (probeGeometry.right-probeGeometry.left)/4")
        tab.locator("#spectrum").click(position={"x": px, "y": 60})
        assert "32 格 · 1000.00 Hz" in tab.inner_text("#inspection")
        tab.press("#spectrum", "ArrowLeft")
        assert "31 格 · 968.75 Hz" in tab.inner_text("#inspection")
        check_spectrum(tab, clean, fs, 50)
        assert "62 格 · 968.75 Hz" in tab.inner_text("#inspection")
        tab.click("#follow")
        check_spectrum(tab, clean, fs, 25)
        assert "26 格 · 812.50 Hz" in tab.inner_text("#inspection")

        # Validate overlap normalisation against a direct calculation.
        snippet = clean[7600:8400].copy()
        snippet -= snippet.mean()
        corr = []
        for k in range(241):
            a, b = snippet[k:], snippet[:len(snippet) - k]
            corr.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        np.testing.assert_allclose(tab.evaluate("Array.from(pitchAt(8000).corr)"), corr, atol=2e-12)
        for width in (320, 375, 768, 1280):
            tab.set_viewport_size({"width": width, "height": 860})
            wait_for(tab, "Math.abs(overviewGeometry.right+18-document.querySelector('#overview').clientWidth)<1")
            assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")
            tab.click('[data-second="0.9"]')
            assert tab.inner_text("#pitch") == "—"
            assert "静音" in tab.inner_text("#diagnosis")
            assert tab.inner_text("#peak") == "—"
            tab.click('[data-second="1.3"]')
            assert tab.inner_text("#peak") == "312.5 Hz"
            assert tab.inner_text("#pitch") == "160.0 Hz"
            left = tab.evaluate("overviewGeometry.left + overviewGeometry.span/2")
            tab.locator("#overview").click(position={"x": left, "y": 65})
            assert tab.input_value("#seekDetail") == "90"
            tab.click("#previous")
            assert tab.input_value("#seek") == "89"
            tab.click("#next")
            assert tab.input_value("#seek") == "90"
            tab.press("#seekDetail", "Home")
            assert "边缘" in tab.inner_text("#diagnosis")
            tab.click('[data-second="0.5"]')
            assert tab.inner_text("#peak") == "812.5 Hz"

        # Hiding the dialog can leave a redraw pending at zero layout width.
        tab.evaluate("""() => {
            document.getElementById('overview').style.display='none';
            drawOverview();
            document.getElementById('overview').style.display='';
            drawOverview();
        }""")
        check_vad(tab)

        # Playback controls should advance the selected frame and respond to stop.
        tab.click("#begin")
        wait_for(tab, "source && step>1 && audioCtx.state==='running'")
        tab.click("#stop")
        assert tab.evaluate("source===null")
        stopped = tab.input_value("#seek")
        tab.wait_for_timeout(100)
        assert tab.input_value("#seek") == stopped

        # Format decoding, little-endian sign, stereo handling and frequency checks.
        for i, (sr, bits, floating, ext) in enumerate((
                (8000, 8, False, False), (16000, 16, False, False),
                (22050, 24, False, False), (44100, 32, False, False),
                (48000, 32, True, True), (96000, 24, False, True))):
            hz = 217.4
            y = .4 * np.sin(np.arange(sr // 2) * (2 * np.pi * hz / sr))
            name = f"音频 {i} — {sr} Hz {bits} bits.wav"
            load(tab, name, make_wav(y, sr, bits, floating, ext))
            assert tab.evaluate("fs") == sr
            assert abs(float(tab.inner_text("#pitch").split()[0]) - hz) < .15
            assert tab.is_hidden("#channelLabel")
            np.testing.assert_allclose(tab.evaluate("Array.from(x)"), y,
                                       atol=2.**(-bits) + 5e-8)
        tone = np.cos(np.arange(fs) * (2 * np.pi * 250 / fs)) * .5
        load(tab, "左右反相.wav", make_wav(np.stack((tone, -tone), axis=1), fs, 16))
        assert tab.is_visible("#channelLabel")
        assert tab.inner_text("#peak") == "250.0 Hz"
        level = 10 * np.log10(np.mean(tone[7800:8200]**2))
        assert tab.inner_text("#level") == f"{level:.1f} dBFS".replace("-", "−")
        for channel in ("1", "mix", "0"):
            tab.select_option("#channel", channel)
            wait_ready(tab)
            if channel == "mix":
                assert tab.inner_text("#pitch") == "—"
                assert tab.inner_text("#level") == "−∞ dBFS"
                assert "反相抵消" in tab.inner_text("#vadAdvice")
                assert "左右均值" in tab.inner_text("#vadSource")
            else:
                assert tab.inner_text("#pitch") == "250.0 Hz"
                assert math.isclose(tab.evaluate("x[0]"), .5 if channel == "0" else -.5)
                assert "反相抵消" not in tab.inner_text("#vadAdvice")
        noise = np.random.default_rng(206).normal(0, .10, fs)
        load(tab, "噪声.wav", make_wav(noise, fs, 16))
        assert "没有足够稳定的周期" in tab.inner_text("#diagnosis")
        load(tab, "超出满刻度.wav", make_wav(tone * 3, fs, 32, floating=True))
        assert "限幅" in tab.inner_text("#metadata")
        assert tab.evaluate("Math.max(...x)") == 1
        load(tab, "长录音.wav", make_wav(np.zeros(31*8000), 8000, 8))
        assert tab.evaluate("duration") == 30
        assert "仅前 30 秒" in tab.inner_text("#metadata")
        for invalid in (b"not a WAV file", make_wav(tone, fs, 16)[:-3],
                        make_wav(np.zeros(50), fs, 16),
                        make_wav(tone * np.nan, fs, 32, floating=True)):
            tab.set_input_files("#file", {"name": "损坏.wav", "mimeType": "audio/wav",
                                          "buffer": invalid})
            tab.wait_for_selector("#alert:not([hidden])")
            assert tab.inner_text("#filename") == "长录音.wav"
            assert "保留" in tab.inner_text("#alert")
            tab.evaluate("document.querySelector('#alert').hidden=true")
        tab.click("#demo")
        wait_ready(tab)
        assert tab.inner_text("#pitch") == "160.0 Hz"
        assert not errors, errors
        assert not requests, requests
        browser.close()


if __name__ == "__main__":
    test_scope()
    print("Scope OK: offline, 4 viewport sizes, FFT, autocorrelation, WAV, VAD, playback and error recovery.")
