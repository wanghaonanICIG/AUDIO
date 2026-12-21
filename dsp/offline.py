"""Build the illustrated audio edition with pandoc. Optional --check uses Playwright and Chromium."""
from pathlib import Path
import base64
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
md = Path("README.md").read_text()
md = re.sub(r"^.*?下载离线图文有声版.*? · ", "", md, flags=re.M)
page = subprocess.check_output(["pandoc", "--fail-if-warnings", "-f", "gfm+tex_math_dollars",
                                "-t", "html5", "--mathml", "--wrap=none"], input=md, text=True)
assert "$" not in page
for link in re.findall(r'href="([^"]+)"', page):
    if link.startswith("#"):
        assert page.count('name="'+link[1:]+'"') == 1 or ('id="'+link[1:]+'"') in page, link
    elif not link.startswith("https:"):
        assert Path(link).is_file(), link


def data(filename, mime):
    return "data:"+mime+";base64,"+base64.b64encode(Path(filename).read_bytes()).decode()


def player(m):
    return '<span class="player">'+m[2]+'<audio preload="none" controls src="'+data(m[1],"audio/wav")+'"></audio></span>'


page = re.sub(r'<a href="([^"]+\.wav)">(.*?)</a>', player, page)
page = re.sub(r'src="([^"]+\.png)"', lambda m: 'src="'+data(m[1],"image/png")+'"',page)
page = re.sub(r'href="([^"]+\.png)"', lambda m: 'href="'+data(m[1],"image/png")+'" download="windows.png"',page)
page = re.sub(r'href="(?!#|https:|data:)', 'href="https://github.com/wanghaonanICIG/AUDIO/blob/signals-and-systems/',page)
page = page.replace('<table>', '<div class="scroll"><table>').replace('</table>', '</table></div>')
page = page.replace('<table ', '<div class="scroll"><table ')
page = page.replace('<th>路线</th>', '<th id="toc">路线</th>')
page = page.replace('</span> · <span class="player">','</span> <span class="player">')
intro = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>信号与系统 × 语音信号处理</title>
<style>
*{box-sizing:border-box}body{font:17px/1.9 system-ui,sans-serif;color:#183951;margin:0;background:#f1f6f6;overflow-wrap:anywhere}
main{margin:auto;max-width:940px;padding:4vw min(5vw,54px);background:white}
a,h2,strong{color:#00695e}a{text-underline-offset:4px}h1,h2,h3{line-height:1.44}
h1{font-size:clamp(28px,5vw,42px)}h2{border-top:2px solid #b8d7d2;padding-top:32px;margin-top:60px;font-size:clamp(22px,3vw,29px)}
img{width:100%;display:block;margin:24px 0}code{color:#97431f;background:#fff2ea;padding:2px 5px;border-radius:5px}
pre,blockquote,details{padding:16px;background:#eef6f5;margin:18px 0;border-radius:8px}
pre code{background:none;padding:0}pre,.scroll,.display{display:block;overflow:auto}
p:has(math[display=block]),.display{overflow-x:auto;background:#f6f9fb;padding:14px}math{font-size:1.08em}summary{cursor:pointer}
table{border-collapse:collapse;min-width:560px;width:100%;font-size:16px}th,td{text-align:left;padding:10px;border-bottom:1px solid #d6e6ea}
th{background:#183951;color:white}.player{display:inline-block;width:48%;min-width:220px;padding:10px;color:#007565}
audio{width:100%;display:block;height:40px}footer{position:fixed;right:12px;bottom:14px;background:#183951;border-radius:32px;padding:5px 15px}footer a{color:white;text-decoration:none}
@media(max-width:550px){.player{width:100%}body{font-size:16px}}
@media print{footer,audio{display:none}img,table{break-inside:avoid}h2{break-before:page}}
</style><main><strong> AUDIO　 /　 图解教程　 ·　 15 讲 </strong>"""
end = """</main><footer><a href="#toc">↑ 目录</a></footer>
<script>document.addEventListener("play",e=>{for(let a of document.querySelectorAll("audio"))if(a!==e.target)a.pause()},true)</script></html>"""
out = Path("dsp/tutorial.html")
out.write_text(intro+page+end)
if "--check" in sys.argv:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path="/usr/bin/chromium")
        tab=b.new_page()
        tab.set_content(out.read_text())
        tab.evaluate("document.fonts.ready")
        assert tab.evaluate("Array.from(document.images).every(i=>i.naturalWidth)")
        for size in (375,1280):
            tab.set_viewport_size({"width":size,"height":800})
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert tab.evaluate("""async()=>{for(const a of document.querySelectorAll("audio")){
            a.muted=true; await a.play();if(!a.duration)return false;a.pause()
        }return true}""")
        print([(x,tab.locator(x).count()) for x in ('img','audio','math','table','details')])
        b.close()
