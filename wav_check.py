import io
import math
import struct
import wave

rate = 16000
buf = io.BytesIO()
with wave.open(buf, "wb") as out:
    out.setnchannels(2)
    out.setsampwidth(2)
    out.setframerate(rate)
    frames = bytearray()
    for n in range(rate):
        t = n / rate
        left = round(8192 * math.sin(2 * math.pi * 440 * t))
        right = round(4096 * math.sin(2 * math.pi * 660 * t))
        frames.extend(struct.pack("<hh", left, right))
    out.writeframes(frames)

buf.seek(0)
with wave.open(buf, "rb") as src:
    assert src.getnchannels() == 2 and src.getsampwidth() == 2
    count = src.getnframes()
    seconds = count / src.getframerate()
    raw = src.readframes(count)
    assert len(raw) == count * 4
    print(count, seconds, len(raw))

pairs = list(struct.iter_unpack("<hh", raw))
for ch in range(2):
    x = [pair[ch] / 32768 for pair in pairs]
    peak = max(abs(v) for v in x)
    rms = math.sqrt(sum(v * v for v in x) / len(x))
    print(ch, round(peak, 4), round(rms, 4))
