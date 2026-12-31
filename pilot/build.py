"""Build private synthetic exam crops. See README for sources and split policy."""
from pathlib import Path
import json
import random
import sys
import zipfile
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont

PROMPT = (
    'Read this handwritten answer crop. Return only JSON with keys "text" (exact retained '
    'handwriting with line breaks, including question and continuation labels), "crossed" '
    '(boolean, any clear cancellation), "diagram" (visible objects and directed edges, '
    'e.g. "cloud -> tree", or "" if none), "uncertain" (boolean). Exclude clearly '
    'cancelled writing. Keep underlines, minus signs and fraction content. If ambiguous '
    'retain readable text and set uncertain. Never complete, correct or grade the answer.'
)
CASES = ('plain', 'underline', 'math', 'cancel', 'replace', 'strike_word', 'ambiguous',
         'continued', 'directed', 'unlinked', 'mixed', 'cancel_last')
WORDS = [
    ('Water','Gravity','Energy','Seeds','Air','Steam','Ice','Heat','Force','Light','Salt','Soil'),
    ('Oxygen','Sugar','Friction','Snow','Sound','Wind','Carbon','Dust'),
    ('Rain','Mass','Roots','Leaves','Wood','Iron','Copper','Magma')]
VERBS = ('rises','cools','boils','moves','falls','sinks','melts','flows','is lost','is stored')


def drawings(path):
    with path.open() as source:
        for line in source:
            item = json.loads(line)
            if item['recognized']:
                yield item


def make(root, output):
    rng = random.Random(173)
    pick, rand = rng.choice, rng.randint
    source = {n: drawings(root / (n+'s.ndjson')) for n in ('sun','tree','cloud')}
    records = []
    used = set()
    output.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(output/'examples.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for split, (name, fonts, count) in enumerate([
            ('train', ('kalam','patrick'), 24), ('validation', ('handlee',), 4),
            ('test', ('architect',), 6)]):
            for i in range(count):
                for kind in CASES:
                    img = Image.new('RGB', (600, 228), (rand(243,255),rand(244,255),rand(231,255)))
                    d = ImageDraw.Draw(img)
                    ink = pick(['#243260','#363739','#082984','#33377f'])
                    face = pick(fonts)
                    font = ImageFont.truetype(str(root/(face+'.ttf')), rand(26,35))
                    if rng.random() < .7:
                        for y in range(rand(10,40),228,rand(38,58)):
                            d.line((0,y,600,y),fill='#bfcedc',width=1)
                    x, y = rand(18,72), rand(12,64)
                    a,b = rng.sample(WORDS[split],2)
                    first,second = a+' '+pick(VERBS),b+' '+pick(VERBS)
                    text, crossed, diagram, uncertain = first, False, '', False
                    ids = []
                    def write(s, u=x, v=y):
                        d.text((u,v),s,font=font,fill=ink)
                        return d.textbbox((u,v),s,font=font)
                    def strike(box, mode):
                        left, top, right, bottom = box
                        mid = (top+bottom)//2
                        if mode == 'underline':
                            d.line((left,bottom+4,right,bottom+4),ink,2)
                        elif mode == 'ambiguous':
                            d.line((left-3,bottom-1,right+4,bottom-4),ink,2)
                        elif mode == 'X':
                            d.line((left,top,right,bottom),ink,3)
                            d.line((left,bottom,right,top),ink,3)
                        else:
                            for j in range(rand(1,3)):
                                d.line((left-5,mid+rand(-5,5),right+6,mid+rand(-5,5)),ink,rand(2,4))
                    if kind in ('directed','unlinked','mixed'):
                        left,right = rng.sample(list(source),2)
                        for label,offset in [(left,rand(25,85)),(right,rand(384,430))]:
                            item = next(source[label])
                            assert item['key_id'] not in used
                            used.add(item['key_id'])
                            ids.append(item['key_id'])
                            scale, dy = rng.uniform(.35,.55), rand(6,40)
                            for xx,yy in item['drawing']:
                                d.line([(offset+u*scale,dy+v*scale) for u,v in zip(xx,yy)],ink,3)
                        if kind == 'unlinked':
                            diagram = left+', '+right
                        else:
                            start,end = 231,368
                            if rand(0,1):
                                start,end,left,right = end,start,right,left
                            arrow = 16 if start < end else -16
                            mid = rand(62,115)
                            d.line((start,mid,end,mid),ink,3)
                            d.line((end-arrow,mid-12,end,mid,end-arrow,mid+12),ink,3)
                            diagram = left+' -> '+right
                        if kind == 'mixed':
                            write(first, x, 179)
                        else:
                            text = ''
                    elif kind in ('underline','ambiguous'):
                        uncertain = kind == 'ambiguous'
                        strike(write(first), kind)
                    elif kind in ('cancel','replace','cancel_last'):
                        crossed = True
                        text = '' if kind == 'cancel' else second
                        strike(write(first,x,y+76*(kind=='cancel_last')), pick(['X','bar']))
                        if text:
                            write(text,x+rand(-9,45),y+76*(kind=='replace'))
                    elif kind == 'strike_word':
                        crossed = True
                        write(a)
                        u = x+font.getlength(a+' ')
                        strike(write(b,u),pick(['bar','X']))
                        tail = pick(VERBS)
                        write(tail,u+font.getlength(b+' '))
                        text = a+' '+tail
                    elif kind == 'math':
                        n,m = rand(4,42),rand(1,4)
                        text = f'{n} - {m} = {n-m}'
                        write(text)
                    elif kind == 'continued':
                        header = f'Q{rand(1,8)} '+pick(['continued',"(cont'd)",'cont.'])
                        write(header)
                        write(first,x,y+65)
                        text = header+'\n'+first
                    else:
                        write(first)
                    buf = BytesIO()
                    img.rotate(rng.uniform(-2.8,2.8),Image.Resampling.BICUBIC,
                               fillcolor=img.getpixel((0,0))).save(buf,'JPEG',quality=rand(60,94))
                    path = f'{name}-{i:02}-{kind}.jpg'
                    archive.writestr(path,buf.getvalue())
                    records.append(dict(path=path, split=name, case=kind, font=face, strokes=ids,
                                        target=dict(text=text,crossed=crossed,diagram=diagram,uncertain=uncertain)))
    (output/'folio_examples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (output/'folio_prompt.txt').write_text(PROMPT)
    (output/'NOTICE.txt').write_text('Synthetic training examples. Drawings adapted from Google Inc., Quick, Draw! '
        'https://github.com/googlecreativelab/quickdraw-dataset (CC BY 4.0 https://creativecommons.org/licenses/by/4.0/). '
        'Scaled and combined with generated marks, arrows and text. Fonts from https://github.com/google/fonts (OFL).')
    print(len(records), 'examples,',len(used),'unique sketches')


if __name__ == '__main__':
    make(*map(Path,sys.argv[1:]))
