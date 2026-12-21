"""Generate compact, GitHub-compatible textbook diagrams. Run from repo root."""
from pathlib import Path
from html import escape
import numpy as np
from scipy.signal import stft
from PIL import Image
from io import BytesIO
from base64 import b64encode
out=Path(__file__).resolve().parent
ink='#142f43'; muted='#456275'; teal='#006a62'; red='#b94324'; blue='#305ba7'
mint='#d5eee7'; peach='#ffe1cf'; ice='#dfeafa'; bg='#f5f8fa'
def rect(x,y,w,h,c,r=12):
    lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def start(h):
    global lines
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 960 {h}" width="960" height="{h}" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
    rect(0,0,960,h,bg,20)
def txt(x,y,s,c=ink,size=26,align='middle',bold=False):
    lines.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{c}" font-size="{size}" font-weight="{700 if bold else 500}">{escape(s)}</text>')
def path(pts,c=teal,w=3):
    d=' '.join(f'{a:.2f},{b:.2f}' for a,b in pts)
    lines.append(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>')
def arrow(x,y,u,v,c=muted):
    path([(x,y),(u,v)],c)
    a=np.arctan2(v-y,u-x)
    path([(u-12*np.cos(a-.6),v-12*np.sin(a-.6)),(u,v),(u-12*np.cos(a+.6),v-12*np.sin(a+.6))],c)
def wave(x,y,width,amp,n,c=teal):
    t=np.linspace(0,1,400)
    path(zip(x+width*t,y-amp*np.sin(2*np.pi*n*t)),c,3.5)
def box(x,y,w,h,label,fill=mint,color=teal,size=26):
    rect(x,y,w,h,fill)
    txt(x+w/2,y+h/2+size*.34,label,color,size,bold=True)
def save(name):
    svg='\n'.join(lines+['</svg>'])
    page.set_content('<style>body{margin:0}svg{display:block}</style>'+svg)
    page.evaluate('document.fonts.ready')
    page.locator('svg').screenshot(path=out/(name+'.png'))
from playwright.sync_api import sync_playwright
pw=sync_playwright().start()
browser=pw.chromium.launch(executable_path='/usr/bin/chromium')
page=browser.new_page(device_scale_factor=1.5)
start(284)
for i,(a,b,d) in enumerate([('语音识别','逐字记下','八点，改成九点'),('语义理解','选择最终时间','09:00'),('语音合成','把回复读出','已设为九点')]):
    y=18+i*86
    box(24,y,198,72,a,[ice,mint,peach][i],[blue,teal,red][i])
    txt(362,y+45,b,muted)
    arrow(490,y+36,548,y+36)
    box(572,y,364,72,d,'white',ink,30)
    if i==2:wave(874,y+36,45,14,3,red)
save('tasks')
start(315)
for j,(label,amp,n,c,note) in enumerate([('原音',19,4,teal,'200 Hz'),('振幅 × 2',38,4,red,'通常更响'),('频率 × 2',19,8,blue,'高八度')]):
    y=55+96*j
    txt(105,y+10,label,c,27,bold=True)
    path([(210,y),(732,y)],'#bacbd5',2)
    wave(210,y,522,amp,n,c)
    txt(840,y+10,note,c,26)
txt(470,303,'相同的 20 毫秒',muted,21)
save('pitch')
start(372)
for j,(label,form,c) in enumerate([('近似 a',[750,1200,2500],teal),('近似 i',[300,2250,2900],red)]):
    y=150+157*j
    txt(95,y-41,label,c,26,bold=True)
    def level(f):return sum(np.exp(-.5*((f-v)/95)**2) for v in form)
    path([(201,y),(914,y)],muted,2)
    for f in range(180,3601,180):
        x=201+f*.198
        path([(x,y),(x,y-110*level(f))],c,7)
    f=np.arange(0,3600,10)
    path(zip(201+f*.198,y-110*level(f)),ink,2)
    for v in form:txt(201+v*.198,y-119,str(v),c,21)
for f in range(0,3601,900):txt(201+f*.198,339,str(f),muted,20)
txt(94,341,'频率 / Hz',muted,20)
save('vowels')
start(410)
t=np.arange(32000)/16000
x=np.cos(2*np.pi*(180*t+3470*t*t/4))
f,u,z=stft(x,16000,nperseg=512,noverlap=480)
v=np.clip((20*np.log10(abs(z[:129])+1e-7)+77)/72,0,1)[::-1]
palette=np.array([[18,44,64],[27,108,124],[95,216,184],[255,213,116]])
pixels=np.stack([np.interp(v,[0,.38,.68,1],a) for a in palette.T],axis=-1)
buf=BytesIO()
Image.fromarray(pixels.astype('uint8')).save(buf,format='PNG')
txt(25,42,'① 每一小段做一次频率分析',ink,25,'start',True)
for j in range(4):
    x0=146+j*197
    rect(x0,62,181,66,'white')
    wave(x0+7,95,167,19,2+j*3,teal)
    arrow(x0+90,137,x0+90,159)
lines.append(f'<image x="138" y="170" width="788" height="180" preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64encode(buf.getvalue()).decode()}"/>')
for i in range(3):txt(118,182+85*i,str(4000-i*2000),ink,20,'end')
txt(42,270,'Hz',muted,22)
txt(138,385,'0 秒',muted,21)
txt(900,385,'2 秒',muted,21)
txt(510,388,'② 按时间拼起来，亮线向上爬',ink,25)
save('spectrogram')
start(325)
for j,(s,ls) in enumerate([('逐帧预测','看 看 _ 看 书 书 _'),('合并相邻重复','看 _ 看 书 _'),('移除空白','看 看 书')]):
    y=22+j*100
    txt(30,y+43,s,ink,25,'start',True)
    for k,v in enumerate(ls.split()):
        box(247+k*99,y,83,64,'空' if v=='_' else v,{'看':mint,'书':ice,'_':peach}[v],{'看':teal,'书':blue,'_':red}[v],29)
    if j<2:arrow(206,y+57,206,y+92)
save('ctc')
start(334)
txt(35,40,'同一时间，两个声音',ink,25,'start',True)
arrow(337,32,916,32)
for i,(s,intervals) in enumerate([('甲',[(210,537)]),('乙',[(432,846)]),('有人说话',[(210,846)]),('同时说话',[(432,537)])]):
    y=60+66*i
    txt(38,y+35,s,ink,24,'start')
    rect(210,y,706,48,'#e6edf1',6)
    for a,b in intervals:rect(a,y,b-a,48,[teal,blue,muted,red][i],6)
    if i==0:txt(330,y+33,'明天开会','white',23)
    if i==1:txt(648,y+33,'几点开始？','white',23)
txt(563,292,'重叠区',red,23,'start',True)
save('overlap')
start(264)
for i,(a,b,c) in enumerate([('文本前端','韵律与声学模型','声码器'),('09:00 → 九点','时长、音高、声谱','声谱 → 波形')]):
    for j,l in enumerate([a,b,c]):
        x=22+j*317
        if i==0:
            box(x,20,276,62,l,[mint,ice,peach][j],[teal,blue,red][j],25)
            if j<2:arrow(x+282,51,x+311,51)
        else:txt(x+138,131,l,ink,24)
txt(159,209,'jiǔ  diǎn',teal,33,bold=True)
for j in range(2):
    t=np.linspace(0,1,100)
    path(zip(359+127*j+110*t,185+(23 if j else -32)*(t if not j else np.sin(t*3))),blue,5)
    wave(672+129*j,201,113,23,5+j,red)
save('tts')
start(290)
for j,l in enumerate(['原始声音','遮住两段','预测目标']):
    y=19+90*j
    txt(28,y+46,l,ink,25,'start',True)
    for i in range(7):
        x0=190+108*i
        unknown=i in [2,3]
        if j==0 or j==1 and not unknown:
            rect(x0,y,92,69,mint)
            wave(x0+5,y+34,82,12+2*i,2+i*.5)
        elif j==1:box(x0,y,92,69,'？',peach,red,28)
        elif unknown:box(x0,y,92,69,['17','42'][i-2],ice,blue,28)
        else:txt(x0+46,y+41,'·',muted,29)
save('mask')
start(314)
for j,name in enumerate(['用户','助手']):
    txt(24,94+92*j,name,ink,25,'start',True)
    rect(135,53+92*j,788,64,'#e5edf0')
box(135,53,251,64,'西湖路十七号')
box(397,145,304,64,'西湖路七十……',ice,blue)
box(595,53,328,64,'不对，是十七！',peach,red)
for x0,y in [(595,117),(701,209)]:path([(x0,y),(x0,261)],red,2)
arrow(595,248,701,248,red)
txt(650,293,'用户打断 → 实际停播',red,24,bold=True)
arrow(135,27,921,27)
save('dialogue')
start(276)
for i,(a,b) in enumerate([('训练样本','录音 + 标签'),('模型预测','“开灯” 30%'),('计算损失','正确答案是开灯')]):
    x0=32+316*i
    box(x0,22,265,64,a,[mint,ice,peach][i],[teal,blue,red][i])
    txt(x0+132,136,b,ink,24)
    if i<2:arrow(x0+272,56,x0+308,56)
path([(796,161),(796,214),(479,214)],red)
arrow(479,214,479,162,red)
txt(637,254,'根据误差调整模型参数',red,23)
txt(55,207,'测试时换一批人，固定参数',teal,24,'start',True)
save('training')
start(276)
txt(28,44,'一帧声音',ink,25,'start',True)
wave(35,137,170,43,5)
arrow(223,137,283,137)
for j,(s,k) in enumerate([('码本 1','17'),('码本 2','42'),('码本 3','8')]):
    y=18+j*84
    box(300,y,168,66,s,ice,blue)
    arrow(478,y+33,521,y+33)
    box(538,y,106,66,k,peach,red,28)
arrow(660,137,717,137)
txt(831,44,'重建近似声音',ink,25,bold=True)
wave(738,137,181,39,5,red)
txt(475,269,'逐级补误差，传送三个编号',muted,21)
save('codec')
browser.close()
pw.stop()
