"""Offline checks for explorer.html. Run python dsp/test_explorer.py.

Requires Python 3, NumPy, Playwright and Chromium. No server or network is used.
"""
import math
import os
from pathlib import Path
import shutil
import unittest

import numpy as np
from playwright.sync_api import sync_playwright

HTML = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
LABS = ("convolution", "poles", "alias", "spectrum")


class Explorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pw = sync_playwright().start()
        cls.addClassCleanup(cls.pw.stop)
        browser_bin = os.environ.get("CHROMIUM") or shutil.which("chromium")
        cls.browser = cls.pw.chromium.launch(executable_path=browser_bin)
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.p = self.browser.new_page(viewport={"width": 1200, "height": 820}, offline=True)
        self.addCleanup(self.p.close)
        self.p.set_default_timeout(5000)
        self.errors = []
        self.requests = []
        self.p.on("pageerror", lambda error: self.errors.append(str(error)))
        self.p.on("request", lambda request: self.requests.append(request.url))
        self.p.set_content(HTML)

    def tearDown(self):
        self.assertEqual(self.errors, [])
        self.assertEqual(self.requests, [])

    def select(self, section):
        self.p.click(f'nav a[href="#{section}"]')
        self.p.wait_for_selector(f'[data-lab="{section}"]')
        self.assertEqual(self.p.locator("[data-lab]:visible").count(), 1)
        self.assertEqual(self.p.locator("nav [aria-current]").get_attribute("href"), "#" + section)

    def move(self, name, value):
        self.p.fill("#" + name, f"{value:g}")

    def test_layout(self):
        for width in (320, 390, 768, 1024, 1440):
            self.p.set_viewport_size({"width": width, "height": 830})
            for lab in LABS:
                with self.subTest(width=width, section=lab):
                    self.select(lab)
                    self.p.wait_for_function("""() => {
                        const graph = document.querySelector("section:not([hidden]) .plot")
                        return graph.clientWidth === graph.viewBox.baseVal.width
                    }""")
                    graph = self.p.locator(".plot:visible")
                    self.assertTrue(graph.get_attribute("aria-label"))
                    self.assertFalse(graph.evaluate("""g => /NaN|undefined|Infinity/.test(g.innerHTML)"""))
                    self.assertLessEqual(
                        self.p.evaluate("document.documentElement.scrollWidth"), width
                    )
                    self.assertEqual(self.p.locator("details:visible").count(), 1)
                    self.p.click("details:visible summary")
                    self.assertLessEqual(
                        self.p.evaluate("document.documentElement.scrollWidth"), width
                    )

    def test_convolution(self):
        self.assertEqual(self.p.inner_text("#resultConv"), "y = [1, 2, 1.5, 1, 0.5]")
        self.assertIn("1×0.5 + 2×0 + 1×1", self.p.inner_text("#eqConv"))
        self.p.click("#prev")
        self.assertIn("y[1] = 2", self.p.inner_text("#sumConv"))
        self.p.click("#prev")
        self.assertTrue(self.p.is_disabled("#prev"))
        self.move("convStep", 4)
        self.assertTrue(self.p.is_disabled("#next"))
        self.assertIn("y[4] = 0.5", self.p.inner_text("#sumConv"))
        self.p.fill("#seqX", "1，  −2    .3")
        self.p.fill("#seqH", "-1, .25")
        self.p.click("#seqForm button")
        self.assertEqual(self.p.inner_text("#resultConv"), "y = [-1, 2.25, -0.8, 0.075]")
        for v in ("0", "1.123", "10", "1,,2", "1 2 3 4 5 6 7", "Infinity", ""):
            with self.subTest(value=v):
                self.p.fill("#seqX", v)
                self.p.click("#seqForm button")
                if v == "0":
                    self.assertEqual(self.p.inner_text("#seqError"), "")
                    self.assertEqual(self.p.inner_text("#resultConv"), "y = [0, 0]")
                else:
                    self.assertIn("请检查", self.p.inner_text("#seqError"))
                    self.assertEqual(self.p.inner_text("#resultConv"), "y = [0, 0]")
        self.p.fill("#seqX", "0")
        self.p.fill("#seqH", "0")
        self.p.click("#seqForm button")
        self.assertTrue(self.p.is_disabled("#convStep"))
        self.assertEqual(self.p.inner_text("#resultConv"), "y = [0]")
        self.p.click("#reset")
        self.assertEqual(self.p.inner_text("#stepRead"), "2 / 4")
        rng = np.random.default_rng(2026)
        for nx in range(1, 7):
            for nh in range(1, 7):
                a = rng.integers(-900, 901, size=nx) / 100
                b = rng.integers(-900, 901, size=nh) / 100
                y = self.p.evaluate("([x,h])=>convolve(x,h)", [a.tolist(), b.tolist()])
                np.testing.assert_allclose(y, np.convolve(a, b), atol=1e-12)

    def test_poles(self):
        self.select("poles")
        for radius in (0.1, 0.75, 0.99, 1.0, 1.05, 1.12):
            self.move("radius", radius)
            for angle in (0, 30, 90, 175, 180):
                with self.subTest(r=radius, theta=angle):
                    self.move("theta", angle)
                    self.assertEqual(self.p.inner_text("#stable"), "稳定" if radius < 1 else "不稳定")
                    # Independent recursion from the displayed rational transfer function.
                    a = radius * math.cos(math.radians(angle))
                    h = [1.0, a]
                    for _ in range(2, 33):
                        h.append(2*a*h[-1] - radius**2*h[-2])
                    actual = self.p.evaluate("poleResponse(+$('radius').value,+$('theta').value)")
                    np.testing.assert_allclose(actual, h, atol=1e-10)
                    self.assertAlmostEqual(float(self.p.inner_text("#poleEight")), h[8], delta=5.1e-6)
        spot = self.p.evaluate("""() => ({x:poleLayout.cx,y:poleLayout.cy-poleLayout.rad*.8})""")
        self.p.locator("#poleGraph").click(position=spot)
        self.assertEqual(self.p.input_value("#theta"), "90")
        self.assertAlmostEqual(float(self.p.input_value("#radius")), 0.8, delta=0.02)

    def test_sampling(self):
        self.select("alias")
        self.assertEqual(self.p.text_content("#observedHz"), "1000Hz")
        for fs in (4000, 8000, 12000, 16000):
            self.p.select_option("#rate", str(fs))
            for tone in (100, 1550, 2000, 4000, 7850, 8000):
                self.move("tone", tone)
                observed = int(self.p.text_content("#observedHz")[:-2])
                self.assertEqual(self.p.is_disabled("#listenAlias"), observed == 0)
                self.assertTrue(0 <= observed <= fs/2)
                n = np.arange(60)
                np.testing.assert_allclose(np.cos(2*np.pi*tone*n/fs),
                                           np.cos(2*np.pi*observed*n/fs), atol=1e-12)

    def test_audio_and_navigation(self):
        self.select("alias")
        for button, expected in (("listenRaw", 7000), ("listenAlias", 1000)):
            self.p.click("#" + button)
            self.p.wait_for_function("source !== null && audio.state === 'running'")
            peak, max_amplitude = self.p.evaluate("""() => {
                const x=source.buffer.getChannelData(0)
                let count=0, amplitude=0
                for(let i=1;i<x.length;i++){
                    if(x[i-1]>=0 && x[i]<0) count++
                    amplitude=Math.max(amplitude,Math.abs(x[i]))
                }
                return [count/source.buffer.duration,amplitude]
            }""")
            self.assertAlmostEqual(peak, expected, delta=1)
            self.assertLess(max_amplitude, 0.05)
            self.p.click("#stop")
            self.assertTrue(self.p.is_disabled("#stop"))
        self.p.click("#listenRaw")
        self.p.wait_for_function("source !== null")
        self.select("poles")
        self.assertTrue(self.p.evaluate("source === null"))

    def test_spectrum(self):
        self.select("spectrum")
        self.p.click('[data-case="short"]')
        self.assertEqual(self.p.text_content("#samples"), "400")
        self.assertEqual(self.p.text_content("#spacing"), "10Hz")
        for length, ratio in ((128, 8), (400, 4), (1600, 1), (2048, 8)):
            n = np.arange(length)
            fft_size = length*ratio
            hz = np.fft.rfftfreq(fft_size, d=1/16000)
            visible = (200 <= hz) & (hz <= 860)
            for hann in (False, True):
                window = np.hanning(length+1)[:-1] if hann else 1
                for tones in ([530], [500, 560]):
                    with self.subTest(length=length, hann=hann, tones=tones):
                        x = sum(np.sin(2*np.pi*f*n/16000) for f in tones)
                        expected = np.abs(np.fft.rfft(x*window, fft_size))[visible]
                        actual = self.p.evaluate(
                            "([bins,L,hann,tones])=>bins.map(f=>magnitude(f,L,hann,tones))",
                            [hz[visible].tolist(), length, hann, tones]
                        )
                        np.testing.assert_allclose(actual, expected, atol=3e-10)
        def sampled_values():
            return self.p.evaluate("""() => Array.from(
                document.querySelectorAll('#specGraph polyline'), p=>p.getAttribute("points")
            )""")
        first = sampled_values()
        self.p.select_option("#padding", "8")
        self.assertEqual(self.p.text_content("#spacing"), "5Hz")
        self.assertEqual(first, sampled_values())
        self.p.click('[data-case="long"]')
        self.assertNotEqual(first, sampled_values())
        self.assertEqual(self.p.text_content("#samples"), "1600")
        self.assertEqual(self.p.text_content("#spacing"), "10Hz")
        self.p.click("#nextLab")
        self.p.wait_for_selector('[data-lab="convolution"]')


if __name__ == "__main__":
    unittest.main(verbosity=2)
