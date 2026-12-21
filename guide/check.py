"""Run from repository root with pandoc, Playwright, Chromium and PyMuPDF."""
from pathlib import Path
import base64, re, subprocess, fitz
from playwright.sync_api import sync_playwright
source=Path('OVERVIEW.md').read_text()
base='https://github.com/wanghaonanICIG/AUDIO/blob/main/'
md=source.replace('[速读版 PDF](guide/quick.pdf) · ','')
# The print edition has its own page index in place of the GitHub jump table.
anchors=re.findall(r'<a name="([^"]+)"></a>',md)
assert len(set(anchors))==10 and anchors==re.findall(r'\]\(#([^)]+)\)',md)
md=re.sub(r'\| 学习顺序 .*?(?=<a name="wave">)', '', md, flags=re.S)
md=re.sub(r'<a name="[^"]+"></a>', '', md)
for path in re.findall(r'\]\(([^)]+)\)',md):
    if path.startswith('https://'):continue
    assert Path(path).is_file()
    if path.endswith('.png'):
        ref='data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()
    else:ref=base+path
    md=md.replace(']('+path+')',']('+ref+')')
content=subprocess.check_output(['pandoc','-f','gfm','-t','html','--wrap=none'],input=md,text=True)
style="""<style>
body{font:10.5pt/1.45 "Noto Sans CJK SC",sans-serif;color:#142f43;margin:0}p{margin:5px 0}
h1{font-size:21pt}h2{font-size:16pt;margin:14px 0 5px}h3{font-size:13pt;margin:12px 0 0}
h2:nth-of-type(odd){break-before:page;margin-top:0}
h2:nth-of-type(even){padding-top:11px;border-top:1px solid #bfd2da}
img{width:79%;display:block;margin:8px auto}
a,strong,h2{color:#006a62}summary{display:none}details{color:#385965;padding:4px 10px;background:#f0f5f6}
ul{padding-left:20px;margin:4px 0}table{width:100%;font-size:10pt}th,td{background:#eff4f5;padding:1px 5px;text-align:left}
hr{border:0;border-top:1px solid #bfd2da}h1~p:first-of-type{font-size:14pt}
</style>"""
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium')
    t=browser.new_page()
    titles=re.findall(r'<h2 [^>]+>(.*?)</h2>',content)
    contents='<div class="index">'+''.join(f'<div>{s} <span>第 {i//2+2} 页</span></div>' for i,s in enumerate(titles))+'</div>'
    content=content.replace('<h2 ',contents+'<h2 ',1)
    style+='<style>.index{margin-top:40px}.index div{border-bottom:1px solid #cfdfde;padding:7px 0;color:#006a62}.index span{float:right;color:#456275}</style>'
    t.set_content(style+content.replace('<details>','<details open>'))
    assert t.locator('img').count()==11 and t.evaluate('Array.from(document.images).every(i=>i.naturalWidth>0)')
    t.evaluate('document.fonts.ready')
    t.pdf(path='guide/quick.pdf',format='A4',margin=dict(top='13mm',bottom='15mm',left='17mm',right='17mm'),print_background=True,display_header_footer=True,header_template='<span></span>',footer_template='<div style="margin:auto;font:10px sans-serif;color:#547080">AUDIO　/　 <span class="pageNumber"></span></div>')
    t.set_content(Path('guide/lab.html').read_text())
    for width in [360,1200]:
        t.set_viewport_size({'width':width,'height':800})
        assert t.evaluate('document.documentElement.scrollWidth <= innerWidth')
        t.locator('#reset').click()
        assert t.inner_text('#result')=='看看书'
        t.locator('select').nth(2).select_option('看')
        assert t.inner_text('#result')=='看书'
        for pair,hz,db in [('200,8',200,'0.0'),('200,16',200,'6.0'),('400,8',400,'0.0')]:
            t.locator(f'[data-pair="{pair}"]').click()
            assert db+' dB' in t.inner_text('#note')
            t.click('#play')
            t.wait_for_function('source && audio.state==="running"')
            assert t.evaluate('source.frequency.value')==hz
    browser.close()
with fitz.open('guide/quick.pdf') as d:
    for p in d:
        print(p.number+1,len(p.get_images()),p.get_text()[:22].strip())
    assert len(d)==6
    assert [len(p.get_images()) for p in d]==[1,2,2,2,2,2]
