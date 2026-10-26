from pathlib import Path
import zipfile,json,xml.etree.ElementTree as E,sys
sys.stdout.reconfigure(encoding='utf-8')
R=Path('D:/DACNTT'); O=R/'outputs/presentation_20261022/report_assets';O.mkdir(exist_ok=True)
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
z=zipfile.ZipFile(R/'docs/BaoCao_DACNTT.docx'); rel={x.attrib['Id']:x.attrib['Target'] for x in E.fromstring(z.read('word/_rels/document.xml.rels'))}
ps=list(E.fromstring(z.read('word/document.xml')).iter('{'+ns['w']+'}p'))
for i,p in enumerate(ps):
 for b in p.findall('.//a:blip',ns):
  t=rel[b.attrib['{'+ns['r']+'}embed']]; name=Path(t).name; dst=O/name
  if not dst.exists():dst.write_bytes(z.read('word/'+t))
  context=[''.join(q.itertext()) for q in ps[max(0,i-1):i+4]]
  print(name,context)
print('END')
