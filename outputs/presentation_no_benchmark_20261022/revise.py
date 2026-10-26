from pathlib import Path
import zipfile,json,re,posixpath,xml.etree.ElementTree as E,sys,html
from copy import deepcopy
from docx import Document
from docx.shared import Pt,RGBColor
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2 as pdfium
sys.stdout.reconfigure(encoding='utf-8')
R=Path('D:/DACNTT/outputs/presentation_no_benchmark_20261022')
A='http://schemas.openxmlformats.org/drawingml/2006/main';P='http://schemas.openxmlformats.org/presentationml/2006/main';REL='http://schemas.openxmlformats.org/package/2006/relationships';OFF='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
data=json.loads(Path('D:/DACNTT/outputs/presentation_20261022/content.json').read_text(encoding='utf-8'))[:16]
data[0]['speech']=data[0]['speech'].replace('Cuối cùng, nhóm trình bày kết quả đã đo và những phần còn cần đánh giá.','Cuối cùng, nhóm minh họa đầu ra bằng một ca demo thực tế để làm rõ cách hệ thống hiển thị câu trả lời và bằng chứng.')
data[15]['speech']+=' Nhóm xin cảm ơn thầy cô và các bạn đã lắng nghe và mong nhận được góp ý.'
data[15]['transition']='Mời thầy cô và các bạn đặt câu hỏi.'
z=zipfile.ZipFile(R/'before/DACNTT_ThuyetTrinh.pptx');parts={n:z.read(n) for n in z.namelist()}
pres=E.fromstring(parts['ppt/presentation.xml']);ids=pres.find('{'+P+'}sldIdLst');removed={x.attrib['{'+OFF+'}id'] for x in list(ids)[16:]}
for x in list(ids)[16:]:ids.remove(x)
parts['ppt/presentation.xml']=E.tostring(pres,encoding='utf-8',xml_declaration=True)
rels=E.fromstring(parts['ppt/_rels/presentation.xml.rels'])
for x in list(rels):
 if x.attrib['Id'] in removed:rels.remove(x)
parts['ppt/_rels/presentation.xml.rels']=E.tostring(rels,encoding='utf-8',xml_declaration=True)
for n in range(1,17):
 name=f'ppt/slides/slide{n}.xml';root=E.fromstring(parts[name])
 for t in root.iter('{'+A+'}t'):
  if t.text:t.text=re.sub(r'^(\d{2}) / 20$',r'\1 / 16',t.text)
 parts[name]=E.tostring(root,encoding='utf-8',xml_declaration=True)
 for name in [f'ppt/notesSlides/notesSlide{n}.xml']:
  if name not in parts:continue
  root=E.fromstring(parts[name])
  for t in root.iter('{'+A+'}t'):
   if not t.text:continue
   t.text=t.text.replace('Cuối cùng, nhóm trình bày kết quả đã đo và những phần còn cần đánh giá.','Cuối cùng, nhóm minh họa đầu ra bằng một ca demo thực tế để làm rõ cách hệ thống hiển thị câu trả lời và bằng chứng.')
   if n==16:t.text=t.text.replace('Để đánh giá toàn diện hơn một ca demo, nhóm tách các thí nghiệm theo từng tầng của hệ thống.','Nhóm xin cảm ơn thầy cô và các bạn đã lắng nghe. Mời thầy cô và các bạn đặt câu hỏi.')
  parts[name]=E.tostring(root,encoding='utf-8',xml_declaration=True)
# Keep only package parts reachable through internal relationships.
keep={'[Content_Types].xml'};todo=[''];visited=set()
while todo:
 owner=todo.pop()
 if owner in visited:continue
 visited.add(owner)
 relname=posixpath.join(posixpath.dirname(owner),'_rels',posixpath.basename(owner)+'.rels') if owner else '_rels/.rels'
 if owner:keep.add(owner)
 if relname not in parts:continue
 keep.add(relname)
 for x in E.fromstring(parts[relname]):
  if x.attrib.get('TargetMode')=='External':continue
  target=x.attrib['Target'];target=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(owner),target))
  if target in parts:todo.append(target)
ct=E.fromstring(parts['[Content_Types].xml'])
for x in list(ct):
 if x.tag.endswith('Override') and x.attrib['PartName'].lstrip('/') not in keep:ct.remove(x)
parts['[Content_Types].xml']=E.tostring(ct,encoding='utf-8',xml_declaration=True)
with zipfile.ZipFile(R/'build/candidate.pptx','w',zipfile.ZIP_DEFLATED) as out:
 for name in parts:
  if name in keep:out.writestr(name,parts[name])
doc=Document(R/'before/DACNTT_KichBanThuyetTrinh.docx')
for child in list(doc._element.body):
 if not child.tag.endswith('sectPr'):doc._element.body.remove(child)
doc.add_paragraph('KỊCH BẢN THUYẾT TRÌNH',style='Title')
doc.add_paragraph('Hỏi đáp đái tháo đường típ 2 với Agentic RAG',style='Heading 1')
doc.add_paragraph('Đoàn Lâm Phúc Khang\nNguyễn Trí Nhân',style='Heading 1')
total=sum(d['seconds'] for d in data)
doc.add_paragraph(f'16 slide · Thời lượng gợi ý khoảng {total//60} phút {total%60:02d} giây, chưa gồm hỏi đáp.')
doc.add_paragraph('Phân công gợi ý',style='Heading 1')
doc.add_paragraph('Phúc Khang: slide 1–10, giới thiệu và pipeline dữ liệu, truy xuất.\nTrí Nhân: slide 11–16, mô hình, kiểm chứng, Agentic và demo.')
doc.add_paragraph('Cách dùng',style='Heading 1')
doc.add_paragraph('Mỗi mục khớp một slide trong PowerPoint, gồm lời thoại, câu chuyển ý và nguồn đối chiếu. Có thể diễn đạt tự nhiên theo lời thoại. Các đường dẫn nguồn tính từ D:/DACNTT/.')
doc.add_paragraph('Nhãn khớp nguồn phản ánh hỗ trợ từ tài liệu, không đồng nghĩa chất lượng lâm sàng đã được xác minh.')
doc.add_page_break()
for i,d in enumerate(data):
 doc.add_paragraph(f'{i+1:02d}. '+d['title'].replace('\n',' '),style='Heading 1')
 p=doc.add_paragraph(f'{"Phúc Khang" if i<10 else "Trí Nhân"} · khoảng {d["seconds"]} giây');p.runs[0].italic=True;p.runs[0].font.size=Pt(10)
 doc.add_paragraph(d['speech'])
 p=doc.add_paragraph();p.add_run('Chuyển ý: ').bold=True;p.add_run(d['transition'])
 p=doc.add_paragraph('Đối chiếu: '+d['source'])
 for run in p.runs:run.font.size=Pt(9);run.font.color.rgb=RGBColor.from_string('506074')
 if i%2==1 and i<15:doc.add_page_break()
 elif i%2==0:doc.add_paragraph('')
out=R/'deliverables/DACNTT_KichBanThuyetTrinh.docx';doc.save(out)
# Content proof generated from the saved DOCX; not a native Word render.
pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'));pdfmetrics.registerFont(TTFont('Arial-Bold','C:/Windows/Fonts/arialbd.ttf'))
styles={'Normal':ParagraphStyle('n',fontName='Arial',fontSize=11.5,leading=13,spaceAfter=5,textColor='#172B43'),'Heading 1':ParagraphStyle('h',fontName='Arial-Bold',fontSize=16,leading=18,spaceBefore=8,spaceAfter=5,textColor='#194B93',keepWithNext=True),'Title':ParagraphStyle('t',fontName='Arial-Bold',fontSize=26,leading=30,spaceAfter=16,textColor='#194B93',keepWithNext=True)}
story=[]
for p in Document(out).paragraphs:
 if p._p.xpath('.//w:br[@w:type="page"]'):story.append(PageBreak());continue
 if p.text:story.append(Paragraph(html.escape(p.text).replace('\n','<br/>'),styles.get(p.style.name,styles['Normal'])))
 else:story.append(Spacer(1,4))
SimpleDocTemplate(str(R/'build/script_proof.pdf'),pagesize=(595.276,841.89),leftMargin=51,rightMargin=51,topMargin=47,bottomMargin=47).build(story)
pdf=pdfium.PdfDocument(str(R/'build/script_proof.pdf'))
for i,page in enumerate(pdf):page.render(scale=1.1).to_pil().save(R/f'preview/script-{i+1:02d}.png')
word='\n'.join(p.text for p in Document(out).paragraphs)
assert not re.search(r'benchmark|pilot|rubric|Hit@|B[1-6]\b',word,re.I)
assert len(ids)==16
print(json.dumps({'slides':len(ids),'script_sections':len(data),'proof_pages':len(pdf),'seconds':total,'parts':len(keep)}))
