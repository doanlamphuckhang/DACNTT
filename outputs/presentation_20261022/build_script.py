from pathlib import Path
import json,sys,subprocess,html
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2 as pdfium
sys.stdout.reconfigure(encoding='utf-8')
R=Path('D:/DACNTT/outputs/presentation_20261022');F=R/'deliverables';F.mkdir(exist_ok=True)
(R/'build').mkdir(exist_ok=True);(R/'preview').mkdir(exist_ok=True)
data=json.loads((R/'content.json').read_text(encoding='utf-8'))
pop='C:/Users/phuck/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe'
if not (R/'raw_page.png').exists():subprocess.run([pop,'-f','1','-singlefile','-scale-to','800','-png','D:/DACNTT/data/raw/vn_moh_guideline_t2dm_2020.pdf',str(R/'raw_page')],check=True)
doc=Document();sec=doc.sections[0];sec.page_height=Cm(29.7);sec.page_width=Cm(21)
sec.top_margin=Cm(1.65);sec.bottom_margin=Cm(1.65);sec.left_margin=Cm(1.8);sec.right_margin=Cm(1.8)
for name in ['Normal','Title','Heading 1','Heading 2']:
 st=doc.styles[name];st.font.name='Arial';st._element.get_or_add_rPr().rFonts.set(qn('w:hAnsi'),'Arial');st.font.color.rgb=RGBColor.from_string('172B43')
doc.styles['Normal'].font.size=Pt(11.5);doc.styles['Normal'].paragraph_format.line_spacing=1.08
doc.styles['Normal'].paragraph_format.space_after=Pt(5)
doc.styles['Heading 1'].font.size=Pt(16);doc.styles['Heading 1'].font.color.rgb=RGBColor.from_string('194B93')
doc.styles['Heading 1'].paragraph_format.space_before=Pt(8)
doc.styles['Heading 1'].paragraph_format.space_after=Pt(5)
doc.core_properties.title='Kịch bản thuyết trình DACNTT'
doc.core_properties.author='Đoàn Lâm Phúc Khang; Nguyễn Trí Nhân'
doc.add_paragraph('KỊCH BẢN THUYẾT TRÌNH',style='Title')
doc.add_paragraph('Hỏi đáp đái tháo đường típ 2 với Agentic RAG',style='Heading 1')
doc.add_paragraph('Đồ án DACNTT · Phiên bản v4.8.1 · 22/10/2026')
doc.add_paragraph('Đoàn Lâm Phúc Khang\nNguyễn Trí Nhân',style='Heading 1')
total=sum(d['seconds'] for d in data)
doc.add_paragraph(f'20 slide · Thời lượng gợi ý: {total//60} phút {total%60:02d} giây, chưa gồm hỏi đáp.')
doc.add_paragraph('Phân công gợi ý',style='Heading 1')
doc.add_paragraph('Phúc Khang: slide 1–10, giới thiệu và pipeline dữ liệu, truy xuất.\nTrí Nhân: slide 11–20, mô hình, kiểm chứng, Agentic và đánh giá.')
doc.add_paragraph('Cách dùng',style='Heading 1')
doc.add_paragraph('Mỗi mục khớp một slide trong PowerPoint, gồm lời thoại, câu chuyển ý và nguồn đối chiếu. Có thể diễn đạt tự nhiên theo lời thoại, tránh đọc lại toàn bộ chữ trên slide. Các nguồn trong mục này là đường dẫn tương đối từ D:/DACNTT/.')
doc.add_paragraph('Lưu ý khi trình bày kết quả',style='Heading 1')
doc.add_paragraph('Phân biệt B1 đã đo và B2 pilot với các bước B3/B4/B5 còn chờ. Điểm rubric 0,9125 không phải độ chính xác 91,25%. Nhãn khớp nguồn đánh giá hỗ trợ từ tài liệu; không đồng nghĩa chất lượng lâm sàng đã được xác minh.')
doc.add_page_break()
for i,d in enumerate(data):
 doc.add_paragraph(f'{i+1:02d}. '+d['title'].replace('\n',' '),style='Heading 1')
 p=doc.add_paragraph(f'{"Phúc Khang" if i<10 else "Trí Nhân"} · khoảng {d["seconds"]} giây');p.runs[0].italic=True;p.runs[0].font.color.rgb=RGBColor.from_string('506074');p.runs[0].font.size=Pt(10)
 doc.add_paragraph(d['speech'])
 p=doc.add_paragraph();p.add_run('Chuyển ý: ').bold=True;p.add_run(d['transition'])
 p=doc.add_paragraph('Đối chiếu: '+d['source']);p.paragraph_format.space_after=Pt(7)
 for run in p.runs:run.font.size=Pt(9);run.font.color.rgb=RGBColor.from_string('506074')
 if i%2==1 and i<19:doc.add_page_break()
 elif i%2==0:doc.add_paragraph('')
doc.add_page_break();doc.add_paragraph('Chuẩn bị phần hỏi đáp',style='Title')
qa=[
('Vì sao dùng cả BM25 và E5?','BM25 giữ khả năng khớp thuật ngữ và con số; E5 bổ sung khớp ngữ nghĩa đa ngôn ngữ. RRF kết hợp hai thứ hạng. Trên B1 hiện tại, hybrid có Hit@5 là 38/42, cao hơn 35/42 của BM25 và 34/42 của E5.'),
('621 chunk và 648 window khác nhau thế nào?','Chunk là đơn vị văn bản đã rà soát. Window là đơn vị nhỏ hơn để lập embedding. Điểm window được quy về chunk cha, còn mô hình sinh đọc chunk cha đầy đủ để giữ ngữ cảnh.'),
('Đồ án có huấn luyện mô hình không?','Không. Các mô hình được nạp trọng số theo revision đã ghi trong mã. Đóng góp hiện tại là tổ chức dữ liệu, hybrid retrieval, cổng kiểm chứng và cơ chế sửa/bổ sung của Agentic.'),
('Agentic đã tốt hơn RAG cơ bản chưa?','Chưa có đủ bằng chứng. Hai phương pháp bằng điểm trên cả 10 câu pilot, còn Agentic tốn thời gian trung bình hơn. B3 và đặc biệt B4 nhiều vế/nhiều nguồn cùng chấm tay sẽ giúp đánh giá đúng phần lợi ích kỳ vọng.'),
('Khớp nguồn có nghĩa câu trả lời đúng về y khoa không?','Không. Nhãn này chỉ cho biết phát biểu được đơn vị bằng chứng trong corpus hỗ trợ theo cổng kiểm chứng. Corpus chưa được xác minh tính cập nhật lâm sàng và nhãn còn cần đối chiếu với người chấm.'),
('Vì sao vẫn hiện ý chưa xác nhận?','Đó là chính sách annotate mặc định của v4.8.1, cho phép nhìn bản nháp đầy đủ cùng nhãn và bằng chứng. Chính sách strict có thể chỉ giữ phần đạt hoặc hiện trích dẫn nguyên văn. Cần nói rõ chính sách khi so sánh kết quả.')]
for q,a in qa:doc.add_paragraph(q,style='Heading 1');doc.add_paragraph(a)
if not (F/'DACNTT_KichBanThuyetTrinh.docx').exists():doc.save(F/'DACNTT_KichBanThuyetTrinh.docx')
print('DOCX created',len(data),'slides',total,'seconds')
# Proof companion: read the saved DOCX, preserving explicit page boundaries.
# This is a content/layout proof, not a native Microsoft Word/LibreOffice render.
pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'));pdfmetrics.registerFont(TTFont('Arial-Bold','C:/Windows/Fonts/arialbd.ttf'))
styles={'Normal':ParagraphStyle('n',fontName='Arial',fontSize=11.5,leading=13.0,spaceAfter=5,textColor='#172B43'),
 'Heading 1':ParagraphStyle('h',fontName='Arial-Bold',fontSize=16,leading=18,spaceBefore=8,spaceAfter=5,textColor='#194B93',keepWithNext=True),
 'Title':ParagraphStyle('t',fontName='Arial-Bold',fontSize=26,leading=30,spaceAfter=16,textColor='#194B93',keepWithNext=True)}
story=[]
check=Document(F/'DACNTT_KichBanThuyetTrinh.docx')
for p in check.paragraphs:
 if p._p.xpath('.//w:br[@w:type="page"]'):story.append(PageBreak());continue
 if p.text:story.append(Paragraph(html.escape(p.text).replace('\n','<br/>'),styles.get(p.style.name,styles['Normal'])))
 else:story.append(Spacer(1,4))
SimpleDocTemplate(str(R/'build/script_content_proof.pdf'),pagesize=(595.276,841.89),leftMargin=51,rightMargin=51,topMargin=47,bottomMargin=47).build(story)
proof=pdfium.PdfDocument(str(R/'build/script_content_proof.pdf'))
for i,page in enumerate(proof):page.render(scale=1.1).to_pil().save(R/f'preview/script-page-{i+1:02d}.png')
print('PROOF pages',len(proof))
print('DOCX structural check',len(check.paragraphs),'paragraphs')
