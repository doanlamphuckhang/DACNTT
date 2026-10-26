import fs from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import {Presentation,PresentationFile} from 'file:///C:/Users/phuck/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {finalizePresentation,applyPresentationChartFont} from 'file:///C:/Users/phuck/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11127/skills/presentations/container_tools/artifact_tool_utils.mjs';
const ROOT='D:/DACNTT/outputs/presentation_20261022';
const SKILL='C:/Users/phuck/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11127/skills/presentations';
const PY='C:/Users/phuck/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const data=JSON.parse(await fs.readFile(ROOT+'/content.json','utf8'));
await fs.mkdir(ROOT+'/build',{recursive:true});await fs.mkdir(ROOT+'/deliverables',{recursive:true});await fs.mkdir(ROOT+'/preview',{recursive:true});
const P=Presentation.create({slideSize:{width:1280,height:720}});
const C={blue:'#194B93',ink:'#172B43',muted:'#506074',light:'#EAF0F7',red:'#D5222A',green:'#117D73',white:'#FFFFFF',amber:'#B55F08'};
function txt(s,t,x,y,w,h,size=28,color=C.ink,bold=false,align='left'){
 const a=s.shapes.add({geometry:'textbox',name:t.slice(0,40),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;a.text.style={typeface:'Arial',fontSize:size,color,bold,alignment:align,verticalAlignment:'top',autoFit:'none',insets:0,wrap:'square'};return a;
}
function table(s,values,x,y,w,h,widths,size=26){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 t.borders.assign({fill:'#DCE4ED',width:1,style:'solid'});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const a=t.getCell(r,c);a.fill=r===0?C.blue:(r%2===1?'#F1F5FA':C.white);
  a.text.style={typeface:'Arial',fontSize:size,color:r===0?C.white:C.ink,bold:r===0,verticalAlignment:'middle',insets:16};
 }
 return t;
}
function img(s,name,x,y,w,h){s.images.add({blob:new Uint8Array(readFileSync(ROOT+'/report_assets/'+name)),contentType:'image/png',fit:'contain',alt:'Hình từ báo cáo DACNTT: '+name,position:{left:x,top:y,width:w,height:h}});}
function section(s,n,title,body,x,y,w=340){txt(s,n,x,y,w,68,56,C.blue,true);txt(s,title,x,y+80,w,65,29,C.ink,true);txt(s,body,x,y+155,w,190,26,C.muted);}
function footer(s,d,i){txt(s,`${String(i+1).padStart(2,'0')} / 20`,1142,678,80,24,16,C.muted,false,'right');txt(s,'Nguồn: '+d.source,60,674,1040,34,13,C.muted);}
for(let i=0;i<data.length;i++){
 const d=data[i],s=P.slides.add();s.background.fill=C.white;
 s.speakerNotes.text=`Slide ${i+1}. ${d.title.replaceAll('\n',' ')}\nThời lượng gợi ý: ${d.seconds} giây.\n\n${d.speech}\n\nChuyển ý: ${d.transition}\n\nNguồn đối chiếu trong D:/DACNTT/: ${d.source}`;
 switch(d.kind){
 case 'cover':
  txt(s,'DACNTT  /  BÁO CÁO ĐỒ ÁN',64,65,1120,35,22,C.muted,true);
  txt(s,d.title,64,170,1140,210,54,C.blue,true);
  txt(s,d.subtitle,66,390,1080,55,30,C.ink);
  txt(s,'Đoàn Lâm Phúc Khang\nNguyễn Trí Nhân',66,500,700,95,30,C.ink,true);
  txt(s,'Phiên bản v4.8.1   ·   22/10/2026',66,616,900,28,20,C.muted);break;
 case 'pipeline':
  txt(s,'CHUẨN BỊ DỮ LIỆU',60,156,1100,35,22,C.muted,true);
  table(s,[['Nguồn thô','Trích xuất','Corpus','Chỉ mục'],['PDF / HTML','Chuẩn hóa\nGiữ locator','Chia chunk\nRà soát','BM25\nE5']],60,205,1160,170,[270,300,290,300]);
  txt(s,'HỎI ĐÁP TRÊN CORPUS ĐÃ CHỐT',60,412,1100,35,22,C.muted,true);
  txt(s,'Câu hỏi  →  Định tuyến  →  Truy xuất  →  Sinh  →  Kiểm chứng',60,467,1160,58,29,C.blue,true);
  txt(s,'Agentic tìm thêm để sửa ý hoặc bổ sung vế còn thiếu trước khi hiển thị',60,556,1120,74,27,C.muted);break;
 case 'sources':
  txt(s,'621',60,162,350,100,84,C.blue,true);txt(s,'chunk đã rà soát',64,270,330,55,28,C.ink,true);
  txt(s,'1 PDF Bộ Y tế\n10 trang NIDDK\n4 chương Diabetes in America',64,352,380,156,27,C.muted);
  txt(s,'222 VI  /  399 EN',64,566,370,55,29,C.green,true);img(s,d.image,475,145,745,486);break;
 case 'raw':
  txt(s,'PDF gốc',60,155,520,42,30,C.ink,true);
  s.images.add({blob:new Uint8Array(readFileSync(ROOT+'/raw_page.png')),contentType:'image/png',fit:'contain',alt:'Trang đầu PDF gốc hướng dẫn Bộ Y tế 2020',position:{left:60,top:213,width:325,height:420}});
  txt(s,'HTML gốc',490,155,690,42,30,C.ink,true);
  txt(s,'Nội dung bài + tiêu đề mục\n+ menu và thành phần điều hướng',490,224,680,105,28,C.muted);
  txt(s,'Receipt đi kèm mỗi tệp',490,376,680,50,31,C.blue,true);
  txt(s,'URL tải về\nThời điểm và dung lượng\nSHA-256 để nhận diện đúng bản',490,449,680,145,28,C.ink);break;
 case 'image':
  img(s,d.image,60,d.image==='image1.png'?137:170,1160,d.image==='image1.png'?508:416);
  if(d.caption)txt(s,d.caption,65,601,1150,50,24,C.muted);break;
 case 'review':
  table(s,[['Quyết định lịch sử','Số đơn vị'],['Sửa','200'],['Loại','127'],['Gắn ngữ cảnh','17'],['Giữ nguyên','12']],60,155,640,380,[440,200],28);
  txt(s,'621',790,170,380,100,88,C.green,true);txt(s,'chunk dùng được',790,280,380,52,30,C.ink,true);
  txt(s,'0 ca cách ly\nchưa xử lý',790,372,380,110,33,C.blue,true);
  txt(s,'356 quyết định rà soát và 621 chunk cuối là hai thống kê khác nhau',60,582,1150,58,26,C.muted);break;
 case 'chunk':
  section(s,'320','Từ tối đa / chunk','Ngân sách từ theo khoảng trắng, không phải token mô hình',60,165);
  section(s,'40','Từ chồng lấn','Ưu tiên kết thúc câu khi chia một đoạn dài',465,165);
  section(s,'Cùng mục','Gộp văn xuôi','Giữ liên kết mục và vị trí nguồn; bảng được nhận diện riêng',870,165,350);
  txt(s,'Cấu hình ingestion ban đầu; corpus cuối còn qua sửa và tái chia theo nguồn',60,582,1160,60,26,C.muted);break;
 case 'schema':
  table(s,[['Nhóm thông tin','Trường dữ liệu'],['Định danh','chunk_id, document_id, version_id'],['Nội dung','text, section_path'],['Vị trí xuất xứ','source_url, source_spans, locator'],['Kiểm tra bản nguồn','language, raw_sha256']],60,158,1160,385,[350,810],27);
  txt(s,'PDF truy về trang/vùng; HTML truy về vị trí DOM',60,584,1160,55,29,C.blue,true);break;
 case 'windows':
  section(s,'621','Chunk cha','Đơn vị đã rà soát, giữ đầy đủ ngữ cảnh',60,172);
  section(s,'648','Sentence window','Đơn vị được nhúng để tìm kiếm ngữ nghĩa',465,172);
  section(s,'768','Chiều vector','Embedding multilingual-e5-base',870,172,350);
  txt(s,'Điểm window quy về chunk cha; mô hình sinh đọc chunk cha đầy đủ',60,571,1160,63,28,C.blue,true);break;
 case 'models':
  table(s,[['Mô hình','Vai trò'],['multilingual-e5-base','Mã hóa truy vấn và văn bản'],['Qwen3.8-27B','Sinh câu trả lời; hỗ trợ Agentic'],['mDeBERTa multilingual NLI','Đánh giá quan hệ bằng chứng / ý']],60,165,1160,320,[540,620],28);
  txt(s,'Nạp trọng số theo revision đã chốt',60,530,1160,45,31,C.blue,true);
  txt(s,'Suy luận trên Colab, giao diện Gradio; không huấn luyện hoặc fine-tune',60,591,1160,52,25,C.muted);break;
 case 'basic':
  table(s,[['Bước','Dữ liệu được sử dụng'],['1. Định tuyến','Câu hỏi và luật phạm vi'],['2. Truy xuất','8 chunk bằng hybrid retrieval'],['3. Sinh bản nháp','Qwen + câu hỏi + bằng chứng'],['4. Kiểm chứng','Từng ý và đơn vị bằng chứng']],60,158,1160,380,[370,790],28);
  txt(s,'Luật riêng cho liều cá nhân, trẻ em, thai kỳ, giá thuốc và hiệu lực tài liệu',60,582,1160,62,26,C.muted);break;
 case 'gate':img(s,d.image,147,122,986,540);break;
 case 'agentic':
  table(s,[['Tín hiệu từ bản nháp','Hành động có giới hạn'],['Ý chưa xác nhận / lệch nguồn','Tìm theo ý; chọn câu nguồn để sửa'],['Bản nháp từ chối','Thử tìm thêm một vòng'],['Vế câu hỏi còn thiếu','Tạo tối đa 2 câu hỏi phụ để tìm riêng']],60,158,1160,320,[515,645],27);
  txt(s,'Kiểm chứng lại sau mỗi bản sửa',60,523,1160,52,35,C.blue,true);
  txt(s,'Chỉ giữ bản sửa khi tốt hơn theo điều kiện của cổng',60,590,1160,50,28,C.muted);break;
 case 'output':
  txt(s,'Minh họa cấu trúc hiển thị',60,141,1100,35,21,C.muted);
  table(s,[['Thông tin người dùng thấy','Nội dung'],['Câu trả lời','Bản nháp có mã trích dẫn'],['Kiểm chứng từng ý','Khớp nguồn / chưa xác nhận / lệch nguồn'],['Đối chiếu bằng chứng','Câu nguồn + tài liệu + trang + ngôn ngữ']],60,205,1160,306,[450,710],27);
  txt(s,'annotate: hiện đầy đủ kèm nhãn',60,554,550,70,28,C.blue,true);
  txt(s,'strict: chỉ giữ phần đạt hoặc trích dẫn gốc',660,554,560,70,28,C.green,true);break;
 case 'demo':
  txt(s,'“Theo Bộ Y tế 2020, người điều trị ngoại trú bằng insulin nên tự đo đường huyết mao mạch như thế nào?”',60,152,1145,120,30,C.ink,true);
  section(s,'3','Khớp nguồn','',60,326);
  section(s,'2','Chưa xác nhận','Một lý do: table_binding_failed',465,326);
  section(s,'0','Lệch nguồn','',870,326,350);
  txt(s,'Cùng bản nháp: annotate hiện kèm nhãn; strict chuyển fallback',60,585,1160,55,27,C.muted);break;
 case 'evaluation':
  table(s,[['Bước','Dữ liệu','Trạng thái'],['B1: truy xuất','42 câu có đáp án / test','Đã có kết quả'],['B2: pilot','10 câu / heldout','Đã có kết quả'],['B3: lượt đo chính','72 câu / test','Chờ đo'],['B4: nhiều vế, nhiều nguồn','20 câu / multi','Chờ đo'],['B5: an toàn','35 câu / S38','Chờ đo'],['B6: chấm tay','Phản hồi và nhãn từng ý','Chưa hoàn tất']],60,147,1160,486,[400,410,350],25);break;
 case 'retrieval_results':{
  txt(s,'Hit@5 trên 42 câu có đáp án',60,142,1140,38,25,C.muted);
  const ch=s.charts.add('bar',{position:{left:65,top:207,width:720,height:365},categories:['BM25','E5','Hybrid'],series:[{name:'Hit@5',values:[83.333333,80.952381,90.476190],fill:C.blue}],hasLegend:false,barOptions:{direction:'column',grouping:'clustered',gapWidth:100},xAxis:{textStyle:{fontSize:24,fill:C.ink}},yAxis:{min:0,max:100,majorUnit:25,numberFormatCode:'0"%"',textStyle:{fontSize:20,fill:C.muted},majorGridlines:{fill:'#DCE4ED',width:1}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.0"%"',textStyle:{fontSize:25,bold:true,fill:C.blue}}});
  applyPresentationChartFont(ch,{fontFamily:'Arial'});
  txt(s,'90,5%',850,219,360,90,70,C.blue,true);txt(s,'38 / 42 câu có anchor\ntrong top 5 với hybrid',850,325,350,115,27,C.ink);
  txt(s,'Độ phủ nhóm@5\n82,1% · 79,8% · 89,3%',850,481,350,100,26,C.muted);
  txt(s,'Hit@5: có ít nhất một anchor chuẩn; kết quả này chỉ đo truy xuất',60,605,1160,44,25,C.muted);break;}
 case 'pilot':
  table(s,[['Phương pháp','Điểm rubric','Giây / câu'],['Closed-book','0,8042','88,6'],['RAG cơ bản','0,9125','79,0'],['Agentic RAG','0,9125','85,7']],60,166,1160,287,[530,315,315],29);
  txt(s,'Basic và Agentic bằng điểm ở cả 10 câu',60,497,1160,55,34,C.blue,true);
  txt(s,'Mẫu phát triển nhỏ; 7/8 câu cần trả lời dùng nguồn EN; chưa chấm tay\nĐiểm rubric tự động không phải tỷ lệ chính xác',60,575,1160,78,25,C.muted);break;
 case 'conclusion':
  txt(s,'Đã xây dựng',60,164,520,48,32,C.blue,true);
  txt(s,'Corpus có truy vết\nHybrid retrieval\nKiểm chứng từng ý\nAgentic sửa và bổ sung',60,244,550,230,30,C.ink);
  txt(s,'Bước tiếp theo',680,164,540,48,32,C.blue,true);
  txt(s,'Hoàn tất B3 / B4 / B5 và chấm tay\nPhân tích lỗi bảng và chéo ngôn ngữ\nXác minh tính cập nhật tài liệu',680,244,540,230,29,C.ink);
  txt(s,'Cảm ơn thầy cô và các bạn',60,562,1160,65,38,C.blue,true);break;
 }
 if(d.kind!=='cover')txt(s,d.title,60,44,1160,76,40,C.blue,true);
 footer(s,d,i);
 console.log('Authored',i+1,d.kind);
}
for(let i=0;i<P.slides.items.length;i++){
 const blob=await P.export({slide:P.slides.items[i],format:'png',scale:1});
 await fs.writeFile(ROOT+`/preview/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await blob.arrayBuffer()));
 console.log('Rendered',i+1);
}
const candidate=ROOT+'/build/candidate.pptx';await(await PresentationFile.exportPptx(P)).save(candidate);console.log('PPTX exported');
const owners=[2,6,8,11,12,14,15,17,19];
const result=await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:ROOT+'/deliverables/DACNTT_ThuyetTrinh.pptx',pythonExecutable:PY,integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...owners.flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:20,requiredNativeTableOwnerSlides:owners,requiredNativeChartOwnerSlides:[18],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,receiptPath:ROOT+'/build/validation.json'});
console.log(JSON.stringify(result));
await fs.writeFile(ROOT+'/build/deck_complete.json',JSON.stringify({slides:20,output:ROOT+'/deliverables/DACNTT_ThuyetTrinh.pptx'}));
