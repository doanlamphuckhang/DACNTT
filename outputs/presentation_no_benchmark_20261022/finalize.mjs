process.env.RUNTIME_NODE_MODULES='C:/Users/phuck/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const fs=await import('node:fs/promises');
const {PresentationFile,FileBlob}=await import('file:///C:/Users/phuck/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs');
const {finalizePresentation}=await import('file:///C:/Users/phuck/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11127/skills/presentations/container_tools/artifact_tool_utils.mjs');
const root='D:/DACNTT/outputs/presentation_no_benchmark_20261022';
const skill='C:/Users/phuck/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11127/skills/presentations';
if(!process.argv.includes('--finalize-only')){
const p=await PresentationFile.importPptx(await FileBlob.load(root+'/build/candidate_v2.pptx'));
for(let i=0;i<p.slides.items.length;i++){
 const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(root+`/preview/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await b.arrayBuffer()));console.log('rendered',i+1);
}
}
console.log(await finalizePresentation({workspaceDir:root,candidatePath:root+'/build/candidate_v2.pptx',finalPath:root+'/deliverables/DACNTT_ThuyetTrinh.pptx',pythonExecutable:'C:/Users/phuck/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],explicitTotalSlideCount:16,fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,receiptPath:root+'/build/validation.json'}));
