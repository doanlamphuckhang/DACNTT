from pathlib import Path
import zipfile,xml.etree.ElementTree as E
r=Path('D:/DACNTT/outputs/presentation_no_benchmark_20261022/build')
with zipfile.ZipFile(r/'candidate.pptx') as z,zipfile.ZipFile(r/'candidate_v2.pptx','w',zipfile.ZIP_DEFLATED) as out:
 for n in z.namelist():
  b=z.read(n)
  if n=='[Content_Types].xml' or n.endswith('.rels'):
   root=E.fromstring(b);namespace=root.tag.split('}')[0][1:];E.register_namespace('',namespace);b=E.tostring(root,encoding='utf-8',xml_declaration=True)
  out.writestr(n,b)
print('OPC namespaces normalized')
