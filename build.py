"""先运行 lab.py，再生成独立网页。使用 --pdf 另生成纸本。"""
from pathlib import Path
from html import escape as esc
import re,base64,sys
from lab import cases
parts=['听觉、发声与录音','信号处理与声学特征','从关键词到深度学习','自动语音识别','复杂声场与说话人','语音合成','从自监督到实时对话']
intro=['从一声“喂”开始，跟踪空气振动怎样变成一串数字。','把一条时间曲线变成可以阅读的声谱图。','亲手设计一盏听得懂口令的台灯。','看机器怎样决定一句话里有几个字，每个字写在哪里。','走进多人会议，分清房间、设备、噪声和人的影响。','让一条站内广播读对字、停对地方、发出自然的声音。','拆开声音大模型，用一条反复更正的留言检验它。']
def embed(f):
    return base64.b64encode(Path('signals',f).read_bytes()).decode()
def lab(j,data):
    part,title,q,exp,m,pairs=data
    s=f'<article class="lab" id="lab{j}"><small>听觉实验　/　{j:02}</small><h2>{title}</h2><b>{q}</b><img alt="{title} · {m}对照图" src="data:image/png;base64,{embed(f"{j:02}.png")}"><div class="players">'
    for i,(label,x) in enumerate(pairs):
        if m=='窗' and i:continue
        s+=f'<label>{"共用音频" if m=="窗" else "甲乙丙"[i]+"　"+label}<audio controls preload="none" src="data:audio/wav;base64,{embed(f"{j:02}-{i+1}.wav")}"></audio></label>'
    return s+'</div><p>'+exp+'</p></article>'
def diagram(txt):
    nodes=[esc(x.strip()) for x in txt.split('|')]
    return '<figure>'+''.join(f'<div><em>{i:02}</em>{x}</div>' for i,x in enumerate(nodes,1))+'</figure>'
nav=body=''
ch=han=fig=0
allp=[]
for k,part in enumerate(parts,1):
    nav+=f'<div class="group"><b>{k:02}　{part}</b>'
    lines=Path(f'{k}.md').read_text().splitlines()
    count=0
    code=False
    for l in lines:
        if l.startswith(chr(96)*3):
            body+='</pre>' if code else '<pre>'
            code=not code
            continue
        if code:
            body+=esc(l)+chr(10)
            continue
        l=l.strip()
        if not l:continue
        if l.startswith('## '):
            count+=1
            ch+=1
            if count>1:body+='</article>'
            title=esc(l[3:])
            nav+=f'<a href="#c{ch}"><i>{ch:02}</i>{title}</a>'
            body+=f'<article id="c{ch}"><small>第{k}篇　{part}　 / 　{ch:02}</small><h2>{title}</h2>'
            if count==1:body+=f'<aside>{intro[k-1]}</aside>'
        elif l.startswith('### '):body+='<h3>'+esc(l[4:])+'</h3>'
        elif l.startswith('@图'):
            body+=diagram(l[2:].strip())
            fig+=1
        else:
            assert not l.startswith('#'),l
            allp.append(l)
            han+=len(re.findall('[一-鿿]',l))
            body+=f'<p>{esc(l)}</p>'
    body+='</article>'
    for j,d in enumerate(cases(),1):
        if d[0]==k:
            nav+=f'<a class="listen" href="#lab{j}">♫　{d[1]}</a>'
            body+=lab(j,d)
    nav+='</div>'
print(han,ch,fig,len(allp),len(set(allp)))
assert fig>=ch
template=Path('layout.html').read_text()
page=template.replace('BOOKNAV',nav).replace('BOOKBODY',body).replace('CHAPTERS',str(ch))
book=Path('speech.html')
book.write_text(page)
if '--pdf' in sys.argv:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path='/usr/bin/chromium',args=['--no-sandbox'])
        t=b.new_page()
        t.set_content(book.read_text())
        t.evaluate('document.fonts.ready')
        assert t.evaluate('Array.from(document.images).every(x=>x.naturalWidth>0)')
        assert t.evaluate('Array.from(document.links).every(x=>!x.hash||document.getElementById(x.hash.slice(1)))')
        for width in [390,1200]:
            t.set_viewport_size({'width':width,'height':850})
            assert t.evaluate('document.documentElement.scrollWidth<=innerWidth')
        t.pdf(path='speech.pdf',format='A4',margin=dict(top='18mm',bottom='19mm',left='19mm',right='19mm'),print_background=True,display_header_footer=True,header_template='<span></span>',footer_template='<div style="margin:auto;font:10px sans-serif;color:#547080">SPEECH　 /　 <span class="pageNumber"></span></div>',outline=True)

        entries=t.eval_on_selector_all('nav .group','gs=>gs.map(g=>[g.firstChild.textContent,Array.from(g.querySelectorAll("a"),a=>[a.hash.slice(1),a.textContent])])')
        assert t.evaluate("""async()=>{for(let a of document.querySelectorAll('audio')){
          a.muted=true;await a.play(); if(Math.abs(a.duration-2)>.001)return false;a.pause()
        }return true}""")
        b.close()
    import fitz
    with fitz.open('speech.pdf') as doc:
        links={l['nameddest']:l['page']+1 for p in doc for l in p.get_links() if 'nameddest' in l}
        toc=[[1,'封面',1],[1,'目录',2],[1,'导读与学习路线',links['c1']-1]]
        for group,items in entries:
            toc.append([1,group,links[items[0][0]]])
            for anchor,title in items:
                toc.append([2,title if anchor.startswith('lab') else title[:2]+'　'+title[2:],links[anchor]])
        doc.set_toc(toc)
        doc.set_metadata({'title':'听见，读懂，开口｜语音技术从入门到前沿','subject':'中文语音技术教程'})
        print(len(doc),'pages,',len(toc),'bookmarks,',len(links),'links')
        doc.saveIncr()
