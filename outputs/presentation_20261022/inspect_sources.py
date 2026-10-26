from pathlib import Path
import json, zipfile, xml.etree.ElementTree as ET, collections, sys
sys.stdout.reconfigure(encoding='utf-8')
R=Path('D:/DACNTT'); O=R/'outputs/presentation_20261022'; O.mkdir(exist_ok=True)
def load(p): return json.loads((R/p).read_text(encoding='utf-8'))
def lines(p): return [json.loads(x) for x in (R/p).read_text(encoding='utf-8').splitlines() if x.strip()]
z=zipfile.ZipFile('C:/Users/phuck/Downloads/KOA_Midterm_Presentation_TDTU.pptx')
ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
slides=[]
for n in sorted([n for n in z.namelist() if __import__('re').match(r'ppt/slides/slide\d+.xml$',n)],key=lambda n:int(__import__('re').search(r'(\d+)\.xml',n)[1])):
 e=ET.fromstring(z.read(n)); slides.append({'slide':n,'text':[x.text for x in e.findall('.//a:t',ns)],'colors':collections.Counter(x.attrib.get('val') for x in e.findall('.//a:srgbClr',ns))})
for n in z.namelist():
 if n.startswith('docProps/thumbnail') and not (O/Path(n).name).exists(): (O/Path(n).name).write_bytes(z.read(n))
if not (O/'template_inspection.json').exists(): (O/'template_inspection.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2),encoding='utf-8')
print('TEMPLATE',len(slides)); print(json.dumps(slides[:5],ensure_ascii=False))
c=lines('data/chunks/review356_v4/chunks.jsonl')
print('CORPUS',len(c),collections.Counter(x['document_id'] for x in c)); print('SAMPLE',json.dumps(c[5],ensure_ascii=False))
for p in ['data/index/e5_sentence_windows_v1/index.json','data/index/e5_sentence_windows_v1/manifest.json','data/chunks/review356_v4/summary.json']:
 print(p,json.dumps(load(p),ensure_ascii=False))
for p in (R/'DACNTT_Colab/results/qwen38_27b_v481_a1_b1_retrieval_test').glob('*.json'):
 if p.stem in ['comparison','run','summary','retrieval']: print('RETRIEVAL',p.name,p.read_text(encoding='utf-8')[:16000])
p=load('DACNTT_Colab/results/qwen38_27b_v481_a1_b2_pilot_heldout_10/comparison.json')
for k,v in p['variants'].items():
 print('PILOT',k,json.dumps({key:v.get(key) for key in ['benchmark','timing','cost','generation','latency']},ensure_ascii=False))
d=load('DACNTT_Colab/results/demo/20261022_052041_bf8b40.json')
print('DEMO',d.keys()); print('QUESTION',d.get('question'));print('DISPLAY',json.dumps(d.get('display'),ensure_ascii=False)[:9000])
print('DONE')
