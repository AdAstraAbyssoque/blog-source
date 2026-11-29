"""Build wide card previews from the original, uncropped Xiaohongshu covers."""
from pathlib import Path
from html import escape
from PIL import Image, ImageOps
from base64 import b64encode
from io import BytesIO

src=Path(__file__).resolve().parents[1]/'source'
target=src/'img/covers/reframed'
target.mkdir(exist_ok=True,parents=True)
# Relative source, feed label, headline lines, subtitle, stock, ink, accent.
designs=(
 ('doubao-phone/01.jpg','设备手记',('豆包手机',),'Agent · 工程与隐私','#ede7da','#352f27','#8a573d'),
 ('chatgpt-native-tools/01.jpg','产品观察',('ChatGPT','原生 Tools'),'工具与模型如何配合','#e6eee5','#254235','#4d7159'),
 ('never-understood-llms/01.jpg','年末手记',('大模型','与流形'),'写在 2025 的尾巴','#ede8de','#35372b','#716347'),
 ('seed-prover/01.jpg','论文笔记',('Seed Prover',),'自动证明 · Agent 工程','#e0e8ef','#2a403e','#4d6a73'),
 ('gemini-25-reasoning/01.jpg','技术报告回顾',('Gemini 2.5',),'Reasoning · Post-training','#e6eaf3','#303a53','#555f8a'),
 ('kimi-k2/01.jpg','技术报告回顾',('Kimi K2',),'训练数据 · 对齐 · Agent','#e8e4ee','#44354c','#775779'),
 ('benchmark-notes/01.webp','评测手记',('Bench',),'全是数商的 Bench','#e5ede5','#293c32','#537360'),
)

def line(x,y,label,size,ink,fam='ui-sans-serif,system-ui,PingFang SC,sans-serif',wt=500,track=0):
    return f'<text x="{x}" y="{y}" fill="{ink}" font-family="{fam}" font-size="{size}" font-weight="{wt}" letter-spacing="{track}">{escape(label)}</text>'

for idx,(rel,label,titles,sub,stock,ink,accent) in enumerate(designs,1):
    src_file=src/'img/xhs'/rel
    im=ImageOps.exif_transpose(Image.open(src_file)).convert('RGB')
    assert im.height>im.width, rel
    original_ratio=im.width/im.height
    im.thumbnail((415,550),Image.Resampling.LANCZOS)
    assert abs(original_ratio-im.width/im.height)<.004
    f=BytesIO()
    im.save(f,'JPEG',quality=81,optimize=True,progressive=True)
    data=b64encode(f.getvalue()).decode()
    h=444
    w=round(h*original_ratio)
    x=880-w//2
    y=78
    paper=f'<rect x="{x-13}" y="{y-13}" width="{w+26}" height="{h+26}" rx="6" fill="#fffdf6" stroke="{accent}" stroke-opacity=".26"/>'
    paper+=f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid meet" href="data:image/jpeg;base64,{data}"/>'
    headline=''.join(line(86,303 if len(titles)==1 else 248+86*i,t,79,ink,wt=650,track=-1.5) for i,t in enumerate(titles))
    content=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 600" width="1200" height="600"><title>{escape(" · ".join(titles))}</title>'
      f'<rect width="1200" height="600" fill="{stock}"/><path d="M58 55H1142M58 545H1142M590 80V520" fill="none" stroke="{accent}" opacity=".38"/>'
      f'<path d="M85 145h39" stroke="{accent}" stroke-width="3"/>{line(86,127,label,29,accent,track=3)}'
      f'{headline}{line(87,414,sub,28,accent)}{line(86,507,"落羽杉  /  FIELD NOTES",20,accent,track=2)}'
      f'{paper}{line(1112,524,f"{idx:02d}",19,accent,track=2)}</svg>')
    out=target/(rel.split('/')[0]+'.svg')
    out.write_text(content+'\n',encoding='utf-8')
    print(rel,im.size,out.name,out.stat().st_size)
