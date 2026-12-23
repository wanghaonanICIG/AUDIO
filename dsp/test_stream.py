"""python dsp/test_stream.py -v. No device, model or network needed."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.signal import lfilter, windows

from stream import Stream, FS, L, HOP, NFFT, ALPHA, run, reference


class StreamTests(unittest.TestCase):
    def check_chunks(self, x, widths):
        machine = Stream()
        rows, consumed = [], 0
        for size in widths:
            part = x[consumed:consumed+size]
            rows.extend(machine.push(part))
            consumed += len(part)
            self.assertLess(len(machine.tail), L)
            self.assertEqual(machine.next_start + len(machine.tail), consumed)
            self.assertEqual(len(rows), max(0, 1+(consumed-L)//HOP))
        self.assertEqual(consumed, len(x))
        # 用不同的滤波接口和窗生成器实现整段对照。
        y = lfilter([1, -ALPHA], [1], x.astype(float))
        w = windows.hann(L, sym=False)
        for frame_no, (start, spectrum) in enumerate(rows):
            self.assertEqual(start, frame_no*HOP)
            expected = np.fft.fft(y[start:start+L]*w, n=NFFT)[:NFFT//2+1]
            np.testing.assert_allclose(spectrum, expected, rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(machine.tail, y[len(rows)*HOP:])

    def test_example_20ms_packets(self):
        machine = Stream()
        starts, tails = [], []
        for _ in range(4):
            result = machine.push(np.ones(320))
            starts.append([start for start,_ in result])
            tails.append(len(machine.tail))
        self.assertEqual(starts,[[],[0,160],[320,480],[640,800]])
        self.assertEqual(tails,[320]*4)

    def test_short_reference(self):
        for length in (0,1,L-1,L,L+HOP):
            x = np.zeros(length)
            starts, spectra = reference(x)
            n = max(0,(length-L)//HOP+1)
            self.assertEqual(spectra.shape,(n,NFFT//2+1))
            np.testing.assert_array_equal(starts,np.arange(n)*HOP)
            self.assertEqual(len(Stream().push(x)),n)

    def test_short_frame_and_hop_boundaries(self):
        for length in (1,399,400,401,559,560,561,1024):
            with self.subTest(length=length):
                self.check_chunks(np.arange(length, dtype=np.int16), [1]*length)

    def test_packet_boundary_impulses(self):
        x = np.zeros(FS)
        for n in range(80, FS-1, 80):
            x[n-1:n+2] = [1.,-.8,.15]
        for packet in (80,160,256,257,320,512,1024,FS):
            self.check_chunks(x, [packet]*((FS+packet-1)//packet))

    def test_random_partitions(self):
        rng = np.random.default_rng(901)
        for n in range(20):
            x = rng.uniform(-1,1,size=int(rng.integers(L,3*FS))).astype(np.float32)
            left, widths = len(x), [0]
            while left:
                width = min(int(rng.integers(1,1800)), left)
                widths.extend([width,0])
                left -= width
            self.check_chunks(x, widths)

    def test_bad_packet_does_not_consume_time(self):
        machine = Stream()
        x = np.linspace(0.,.5,320)
        machine.push(x)
        tail = machine.tail.copy()
        x[:] = -1
        for bad in ([np.nan], [np.inf], np.zeros((2,10))):
            with self.assertRaises(ValueError):
                machine.push(bad)
        np.testing.assert_array_equal(machine.tail,tail)
        self.assertEqual(machine.previous,.5)
        self.assertEqual(machine.next_start,0)

    def test_run_contains_all_six_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)/"test.jsonl"
            stats = run(61,report=dest)
            logs = [json.loads(row) for row in dest.read_text().splitlines()]
            self.assertEqual([row["seconds"] for row in logs],[60,61])
            self.assertEqual(stats["frames"],6098)
            self.assertEqual(stats["samples"],61*FS)
            self.assertLess(stats["max_abs_error"],1e-10)
            self.assertIsNone(stats["max_lag_ms"])


if __name__ == '__main__':
    unittest.main()
