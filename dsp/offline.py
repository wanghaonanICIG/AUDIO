"""Render README with local MathML/assets/labs. Optional flags: --check --pdf."""
from pathlib import Path
import argparse
import base64
import json
import os
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "dsp"
HTML = HERE / "tutorial.html"
PDF = HERE / "tutorial.pdf"
BASE = "https://github.com/wanghaonanICIG/AUDIO/blob/signals-and-systems/"
NAMES = ["波形与时间", "系统的性质", "离散卷积", "频率响应", "极点与稳定",
         "采样与混叠", "傅里叶分析与窗", "数字滤波", "短时傅里叶变换", "自相关与基频",
         "声源与声道", "Mel 与倒谱", "语音活动检测", "语音降噪", "远场会议",
         "流式分帧", "掩码与相位", "复现实验与自测"]
TOPICS = {1: "时域",4: "变换域",6: "数字处理",9: "语音分析",13: "实战",16: "进阶",18: "复习"}
LABS = {3: ("explorer#convolution","逐步手算卷积"),5: ("explorer#poles","移动极点"),
        6: ("explorer#alias","改变采样率"),7: ("explorer#spectrum","比较分析窗"),
        9: ("scope","听声音，看声谱"),10: ("scope","核对基频"),11: ("scope","比较两个元音"),
        13: ("scope#vad","调整语音检测门限"),16: ("explorer#framing","逐包观察分帧")}


def encoded(relative):
    return base64.b64encode((ROOT / relative).read_bytes()).decode("ascii")


def player(m):
    src, label = m.groups()
    return (f'<span class="player">{label}<audio preload="none" controls aria-label="{label}" '
            f'src="data:audio/wav;base64,{encoded(src)}"></audio></span>')


def render():
    md = (ROOT / "README.md").read_text()
    md = re.sub(r"^.*?下载离线图文有声版.*? · \[实验脚本", "[实验脚本", md, flags=re.M)
    page = subprocess.check_output(["pandoc", "--fail-if-warnings", "-f", "gfm+tex_math_dollars",
                                    "-t", "html5", "--mathml", "--wrap=none"], input=md, text=True)
    assert "$" not in page, "unconverted TeX"
    for link in re.findall(r'href="([^"]+)"', page):
        if link.startswith("#"):
            assert f'name="{link[1:]}"' in page or f'id="{link[1:]}"' in page, link
        elif not link.startswith("https:"):
            assert (ROOT / link).is_file(), link
    assert page.count("<h2 ") == len(NAMES)
    index = []
    for i,name in enumerate(NAMES,1):
        tag = f"s{i:02}" if i<=17 else "lab"
        if i in TOPICS:
            index.append(f"<small>{TOPICS[i]}</small>")
        index.append(f'<a href="#{tag}"><i>{i:02d}</i>{name}</a>' if tag!="lab"
                     else f'<a href="#{tag}"><i>＋</i>{name}</a>')
        anchor = f'<p><a name="{tag}"></a></p>'
        assert anchor in page
        page = page.replace(anchor, f'<div class="anchor" id="{tag}"></div>')
        if i in LABS:
            key, label = LABS[i]
            page = re.sub(r'(<h2 [^>]+>'+f'{i:02}'+r'[^<]*</h2>)',
                          r'\1'+f'<button data-open="{key}">动手试试　·　{label} ↗</button>',page)
    for key in ("explorer","scope"):
        page = re.sub(r'(<a href="https://github.com/[^"]+/dsp/'+key+r'\.html")>',
                      rf'\1 class="lab" data-open="{key}">',page)
    # Keep the two general-purpose links on the cover. In a lesson, link
    # directly to the same tab as its experiment button.
    sections = re.split(r'(?=<div class="anchor")',page)
    assert len(sections)==len(NAMES)+1
    for i,(key,_) in LABS.items():
        first=key.split("#")[0]
        sections[i]=sections[i].replace(f'class="lab" data-open="{first}"',f'class="lab" data-open="{key}"')
    page="".join(sections)
    page = re.sub(r'<a href="([^"]+\.wav)">(.*?)</a>', player, page)
    page = re.sub(r'src="([^"]+\.png)"', lambda m:f'src="data:image/png;base64,{encoded(m[1])}"',page)
    page = re.sub(r'href="([^"]+\.png)"', lambda m:f'href="{BASE}{m[1]}" data-plot="data:image/png;base64,{encoded(m[1])}"',page)
    page = re.sub(r'href="(?!#|https:|data:)', 'href="'+BASE,page)
    page = re.sub(r'<table\b','<div class="scroll"><table',page).replace('</table>', '</table></div>')
    page = page.replace('</span> · <span class="player">','</span> <span class="player">')
    template = (HERE / "reader.html").read_text()
    labs = {lab: encoded("dsp/"+lab+".html") for lab in ("explorer","scope")}
    HTML.write_text(template.replace("__INDEX__","".join(index)).replace("__ARTICLE__",page)
                    .replace("__LABS__",json.dumps(labs)))


def check(tab):
    errors=[]
    tab.on("pageerror",lambda e: errors.append(str(e)))
    assert tab.evaluate("Array.from(document.querySelectorAll('article img')).every(i=>i.naturalWidth>0)")
    assert tab.locator('article .anchor').count()==18
    assert tab.locator("article img").count()==24
    assert tab.locator("button[data-open]").count()==len(LABS)
    assert tab.locator("a.lab").evaluate_all("links=>links.map(a=>a.dataset.open)")==[
        "explorer","scope","scope#vad","explorer#framing"]
    assert tab.evaluate("""[...document.querySelectorAll('a.lab,a[data-plot]')].every(a=>
        a.href.startsWith("https://github.com/"))""")
    with tab.expect_download() as saved:
        tab.locator('a[data-plot]').click()
    assert saved.value.path().read_bytes()==(ROOT/"signals/05.png").read_bytes()
    assert tab.evaluate("""[...document.querySelectorAll('a[href^="#"]')].every(a=>
      document.getElementById(a.hash.slice(1)))""")
    for width in (360,768,1280):
        tab.set_viewport_size({"width":width,"height":850})
        assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth"),width
        tab.locator("article img").first.click()
        assert tab.locator("#zoom").is_visible()
        tab.click("#fit")
        assert tab.locator("#enlarged").evaluate("e=>e.clientWidth>e.parentNode.clientWidth")
        tab.keyboard.press("Escape")
        assert not tab.locator("#zoom").is_visible()
        if width<=768:
            tab.click("#menu")
            tab.click('aside a[href="#s10"]')
            assert not tab.locator("aside").is_visible()
        if width==360:
            assert tab.evaluate("Array.from(document.querySelectorAll('article .scroll')).every(e=>e.scrollWidth<=e.clientWidth+1)")
            assert tab.evaluate("document.getElementById('s10').getBoundingClientRect().top<20")
            tab.locator("#s17").evaluate("e=>e.scrollIntoView()")
            tab.wait_for_selector('aside a[href="#s17"][aria-current]',state="attached")
            tab.click("#menu")
            assert tab.evaluate("""()=>{const a=document.activeElement, r=a.getBoundingClientRect();
                return a.hash==="#s17"&&r.y>0&&r.bottom<innerHeight}""")
            tab.keyboard.press("Escape")
            assert tab.evaluate("document.activeElement.id==='menu'")
        if width==768:
            continue
        for name in dict.fromkeys(k for k,label in LABS.values()):
            tab.locator(f'[data-open="{name}"]').first.click()
            sel={"scope":"#filename","scope#vad":"#vadChart"}.get(name,f'[data-lab="{name.partition("#")[2]}"]')
            frame=tab.frame_locator("iframe")
            frame.locator(sel).wait_for(state="visible",timeout=8000)
            if name=="explorer#framing":
                for expected in ("0","2","4"):
                    frame.locator("#pushPacket").click()
                    assert frame.locator("#frameCount").inner_text()==expected
                    assert frame.locator("#tailLength").inner_text()=="320"
                assert "55 ms 凑齐，60 ms 交付" in frame.locator("#frameTimes").inner_text()
            if name=="scope#vad":
                frame.locator('[data-vad="noisy"]').click()
                assert "漏掉" in frame.locator("#vadAdvice").inner_text()
                frame.locator("#openDb").fill("2")
                assert frame.locator("#vadIntervals").inner_text()=="[0.115, 1.800) s"
                assert frame.locator("#vadCount").inner_text()=="开门 2 次 · 保留 1 段"
                frame.locator("#vadLower").click()
                assert frame.locator("#vadIntervals").inner_text().split()==["[0.115,","0.885)","s","[0.915,","1.705)","s"]
            if name=="scope" and width==1280:
                frame.locator("#file").set_input_files(str(HERE/"clean.wav"))
                frame.locator("#filename").filter(has_text="clean.wav").wait_for()
                frame.locator("#seek").fill("130")
                assert frame.locator("#peak").inner_text()=="312.5 Hz"
                assert "160" in frame.locator("#pitch").inner_text()
            tab.click("#close")
            tab.locator("iframe").wait_for(state="detached")
    assert tab.evaluate("""async()=>{for(const a of document.querySelectorAll("audio")){
        a.muted=true; await a.play();if(!a.duration)return false;a.pause()
    }return true}""")
    assert tab.evaluate("""()=>{
        const sections=[...document.querySelectorAll('details')];
        sections[0].open=true;
        window.dispatchEvent(new Event("beforeprint"));
        const opened=sections.every(s=>s.open);
        window.dispatchEvent(new Event("afterprint"));
        const restored=sections[0].open&&sections.slice(1).every(s=>!s.open);
        sections[0].open=false;
        return opened&&restored;
    }""")
    assert not errors,errors
    print([(x,tab.locator(x).count()) for x in ('img','audio','math','table','details','button[data-open]')])


def print_book(tab):
    import fitz
    tab.emulate_media(media="print")
    tab.evaluate("""()=>{
        document.querySelectorAll('details').forEach(d=>d.open=true);
        const lead=document.querySelector("article p:nth-of-type(2)");
        lead.innerHTML='<a href="https://github.com/wanghaonanICIG/AUDIO/raw/refs/heads/signals-and-systems/dsp/tutorial.html">配套有声版与实验工具</a>　·　'+lead.innerHTML;
        lead.classList.add("print-resource");
        document.querySelectorAll("audio").forEach(a=>a.remove());
        document.querySelectorAll('.anchor').forEach(a=>{
          let heading=a.nextElementSibling;
          heading.id=a.id;
          a.remove()
        });
        let section="cover";
        document.querySelectorAll("article h2,article img").forEach(item=>{
          if(item.tagName==="H2")section=item.id;
          else item.dataset.section=section
        });
        const poleImage=document.querySelector('img[data-section="s05"]');
        poleImage.closest("p").previousElementSibling.id="pole-note";
        let toc=document.createElement("section");
        toc.className="index";toc.innerHTML='<h3>目录</h3>'+document.querySelector("aside").innerHTML;
        toc.querySelector(".brand").remove();
        document.querySelector("article h2").before(toc);
        const tables=document.querySelectorAll("article .scroll");
        tables[1].remove();
        const symbol=toc.previousElementSibling;
        if(symbol.tagName==="P")toc.append(symbol);
        const coverImage=document.querySelector("article img");
        coverImage.style.maxHeight="69mm";
        toc.id="index";
        document.querySelectorAll(".index a").forEach(a=>{
          const pageLabel=document.createElement("span");pageLabel.className="folio";
          pageLabel.style.marginLeft="auto";a.append(pageLabel)
        });
    }""")
    tab.evaluate("document.fonts.ready")
    footer = '<div style="margin:auto;font:10px sans-serif;color:#547080">SPEECH DSP　/　<span class="pageNumber"></span></div>'
    opts=dict(format="A4",margin=dict(top="16mm",bottom="17mm",left="17mm",right="17mm"),
            print_background=True,display_header_footer=True,header_template="<span></span>",footer_template=footer)
    with fitz.open(stream=tab.pdf(**opts),filetype='pdf') as first:
        starts={l["nameddest"]:p+1 for page in first for l in page.get_links()
                if (p:=l.get("page")) is not None and p>=0 and "nameddest" in l}
    tab.evaluate("""starts=>document.querySelectorAll(".index a").forEach(a=>{
      a.querySelector(".folio").textContent=starts[a.hash.slice(1)]
    })""",starts)
    tab.pdf(path=str(PDF),**opts)
    with fitz.open(PDF) as book:
        anchors={l["nameddest"]:p+1 for page in book for l in page.get_links()
                 if (p:=l.get("page")) is not None and p>=0 and "nameddest" in l}
        assert starts==anchors and anchors["s01"]==3
        assert not any(l.get('uri','').startswith('data:') for p in book for l in p.get_links())
        toc=[[1,"封面",1],[1,"目录",2]]
        for i,name in enumerate(NAMES,1):
            key=f"s{i:02}" if i<=17 else "lab"
            toc.append([1,f"{i:02}　{name}" if i<=17 else name,anchors[key]])
        book.set_toc(toc)
        book.set_metadata({"title":"信号与系统 × 语音信号处理","subject":"中文图解与可复现实验"})
        print(len(book),"pages.",len(toc),"bookmarks. Short pages:",
              [(p.number+1,len(p.get_text())) for p in book if len(p.get_text())<135])
        book.saveIncr()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--pdf",action="store_true")
    args=cli.parse_args()
    render()
    if args.check or args.pdf:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path=shutil.which("chromium"))
            tab=browser.new_page(offline=True)
            tab.set_content(HTML.read_text())
            tab.evaluate("document.fonts.ready")
            if args.check:
                check(tab)
            if args.pdf:
                print_book(tab)
            browser.close()
