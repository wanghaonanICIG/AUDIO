"""Check the examples in the branch README. Run python -B dsp/test_lesson.py."""
import csv
from pathlib import Path
import re
import unittest

import numpy as np
from scipy import signal
from scipy.io import wavfile

from check_run import minute_counts, read, verify
from demo import FS, denoise, power_features, vowel
from masks import check_examples

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class Lesson(unittest.TestCase):
    def test_hand_calculations(self):
        np.testing.assert_allclose(np.fft.fft([1,0,-1,0]),[0,2,0,2],atol=1e-12)
        np.testing.assert_allclose(np.convolve([1,2,1],[1,0,.5]),[1,2,1.5,1,.5])
        frequencies=np.array([250,500])
        gain=np.abs(1+.5*np.exp(-2j*np.pi*frequencies*.002))
        np.testing.assert_allclose(gain,[.5,1.5])
        check_examples()

    def test_features_against_library(self):
        fs, source = wavfile.read(HERE / "clean.wav")
        self.assertEqual(fs,FS)
        self.assertEqual(len(source),28800)
        x=source.astype(float)/32768
        X,f,bank,mel,cepstra=power_features(x)
        self.assertEqual(mel.shape,(178,40))
        self.assertEqual(cepstra.shape,(178,13))
        self.assertTrue(np.isfinite(cepstra).all())
        self.assertTrue(np.all(bank>=0))
        np.testing.assert_allclose(f[32],1000.)
        opts=dict(fs=fs,nperseg=400,noverlap=240,nfft=512,window="hann")
        _,t,Z=signal.stft(x,**opts,boundary=None,padded=False)
        self.assertEqual(X.shape,(178,257))
        np.testing.assert_allclose(X/200.,Z.T,atol=1e-12)
        self.assertAlmostEqual(t[0],.0125)
        _,t,Z=signal.stft(x,**opts)
        self.assertEqual(Z.shape,(257,181))
        self.assertEqual(t[0],0.)
        np.testing.assert_allclose(signal.istft(Z,**opts)[1],x,atol=1e-12)

    def test_reproducible_snr(self):
        gap=np.zeros(3200)
        s=np.r_[gap,vowel([750,1200,2550],100),gap,vowel([300,2250,2900],100),gap]
        y=np.random.default_rng(2026).standard_normal(s.size)
        y=s+y*(np.linalg.norm(s)/np.linalg.norm(y))
        np.testing.assert_array_equal(wavfile.read(HERE/"noisy.wav")[1],np.rint(y*32767))
        for wrong,expected in ((False,8.72),(True,2.93)):
            estimate=denoise(y,wrong)[0]
            score=20*np.log10(np.linalg.norm(s)/np.linalg.norm(estimate-s))
            self.assertAlmostEqual(score,expected,places=2)

    def test_noise_experiments(self):
        with (HERE/"noise-trials.csv").open(encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),640)
        for name,median in zip(("均匀白噪声","后段变响","后段变轻","背景换频带"),(8.83,.55,8.01,2.55)):
            for level in (-5,0,5,10):
                matched=[r for r in rows if r["condition"]==name and int(r["input_snr_db"])==level]
                self.assertEqual({int(r['seed']) for r in matched},set(range(7300,7340)))
                if not level:
                    self.assertAlmostEqual(np.median([float(r["improvement_db"]) for r in matched]),median,places=2)

    def test_readme_links_and_snippets(self):
        text=(ROOT/"README.md").read_text(encoding="utf8")
        for link in re.findall(r'\]\(([^)]+)\)',text):
            if link.startswith('#'):
                self.assertEqual(text.count(f'name="{link[1:]}"'),1)
            elif link.startswith('https://github.com/wanghaonanICIG/AUDIO/raw/refs/heads/signals-and-systems/'):
                self.assertTrue((ROOT/link.split('signals-and-systems/',1)[1]).is_file())
            elif '://' not in link:
                self.assertTrue((ROOT/link).is_file(),link)
        for snippet in re.findall(r'`{3}python\n(.*?)`{3}',text,flags=re.S):
            compile(snippet,"README.md","exec")

    def test_report_sanity(self):
        # 故意破坏一分钟的日志，保证检查器能区分“每帧相等”和“跑够时长”。
        row=dict(start_utc='example',realtime=True,seconds=60,elapsed_s=60.1,frames=5998,
                 packets=4462,samples=960000,max_buffer=399,tail=320,max_abs_error=0.,
                 lag_over_10ms=5,max_lag_ms=19.)
        fast=[dict(row,realtime=False,elapsed_s=.12,lag_over_10ms=None,max_lag_ms=None)]
        self.assertEqual(verify(fast,[row],60),row)
        for changes in (dict(seconds=0),dict(elapsed_s=59.9),dict(frames=5997),
                        dict(max_buffer=400),dict(packets=4463),dict(max_abs_error=.01),
                        dict(max_buffer=319),dict(tail=319),dict(realtime=False),
                        dict(max_lag_ms=np.nan),dict(max_lag_ms=9),dict(lag_over_10ms=0)):
            with self.assertRaises(ValueError):
                verify(fast,[dict(row,**changes)],60)

    def test_minute_statistics(self):
        live=[dict(packets=100,lag_over_10ms=2),dict(packets=210,lag_over_10ms=3)]
        self.assertEqual(minute_counts(live,1),(100,2))
        self.assertEqual(minute_counts(live,2),(110,1))
        for missing in (0,3):
            with self.assertRaises(ValueError):
                minute_counts(live,missing)

    def test_published_stream_reports(self):
        live=read(HERE/"runs/realtime.jsonl")
        row=verify(read(HERE/"runs/fast.jsonl"),live)
        self.assertEqual(minute_counts(live,54),(4482,12))
        self.assertEqual(minute_counts(live,68),(4470,79))
        self.assertEqual(row["packets"],536460)
        self.assertEqual(row["frames"],719998)
        self.assertEqual(row["max_abs_error"],0.)
        self.assertEqual(row["lag_over_10ms"],1486)
        self.assertEqual(row["max_lag_ms"],152.317)
        lesson=(ROOT/"README.md").read_text(encoding="utf-8").split('name="s16"')[1].split('name="s17"')[0]
        for key in ("samples","frames","packets","lag_over_10ms","max_lag_ms"):
            self.assertIn(f"{row[key]:,}",lesson)
        self.assertIn(f"{row['lag_over_10ms']/row['packets']:.3%}",lesson)


if __name__ == "__main__":
    unittest.main()
