"""Generate the two Colab notebooks that build their bundle from DACNTT.zip on My Drive.

make() writes the demo notebook (setup, then the Gradio interface), make_benchmark() the benchmark notebook (setup,
then the protocol steps of docs/THIET_KE_BENCHMARK.md and one report) and make_baselines() the notebook of step B6
(published RAG architectures against the system). All share the first two cells.
"""
import json
from pathlib import Path
from textwrap import dedent

from claim_gate import VERSION
from core import DOMAIN

# 'auto' names the run after the source ZIP (see MOUNT_CELL): the same ZIP resumes its run, a new ZIP starts a new one.
RUN_ID = 'auto'
# B3 run whose answers of the system's own methods the baselines notebook labels again and compares with. It must
# come from the same ZIP, so it defaults to the run of this ZIP.
MAIN_RUN_ID = 'auto'

CONFIG_CELL = r"""
from pathlib import Path
import os
import sys

MY_DRIVE = Path('/content/drive/MyDrive')
ARCHIVE_NAME = 'DACNTT.zip'
SOURCE_ZIP = MY_DRIVE / ARCHIVE_NAME          # ZIP mã nguồn trên My Drive
DRIVE_FOLDER = MY_DRIVE / 'DACNTT_Colab'      # gói Colab và kết quả

PROFILE = '{{PROFILE}}'{{PROFILE_NOTE}}
ENGINE = 'transformers'       # transformers hoặc vllm (máy chủ vLLM riêng, chỉ cho cấu hình bf16)
VLLM_MTP = True               # vllm: thử giải mã đoán trước bằng đầu MTP, tự bỏ nếu máy chủ không khởi động được
RUN_ID = '{{RUN_ID}}'              # 'auto': đặt tên theo mã của DACNTT.zip; ghi một tên cụ thể để đọc lại lượt cũ
DISPLAY_POLICY = 'annotate'   # annotate: hiện toàn bộ câu trả lời kèm nhãn từng ý; strict: chỉ hiện ý đã khớp nguồn
EXPECTED_GATE_CODE = '{{GATE_CODE}}'   # mã bộ kiểm chứng của DACNTT.zip đi kèm, notebook tự kiểm tra
APPROVE_INSTALL = True
APPROVE_DOWNLOADS = True
{{OPTIONS}}

os.environ.update({'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_DISABLE_TELEMETRY': '1',
                   'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
                   'PYMUPDF_SUGGEST_LAYOUT_ANALYZER': '0'})
"""

DEMO_OPTIONS = r"""
SHARE_LINK = True             # True: đường dẫn gradio.live có mật khẩu; False: xem demo ngay trong notebook
DEMO_PASSWORD = ''            # để trống: tạo mật khẩu ngẫu nhiên
# Mỗi câu hỏi được lưu trong DACNTT_Colab/results/demo trên Drive. Benchmark chạy ở notebook DACNTT_Benchmark.ipynb.
"""

BENCHMARK_OPTIONS = r"""
# Giai đoạn, mỗi giai đoạn là một lần Run all; chạy lại cùng RUN_ID là chạy tiếp từ kết quả đã lưu trên Drive.
#   check: B0, B1 (vài phút)   pilot: thêm B2 (khoảng 1 giờ)   report: dựng lại báo cáo, không nạp mô hình
#   main: cả B0 đến B5 trong một lần; nếu B2 không đạt, notebook dừng trước B3.1 (13 đến 15 giờ)
# Có thể thay bằng một bộ tên bước, ví dụ ('safety',), để chạy riêng các bước đó.
STAGE = 'main'

# Thiết kế của lượt đo. Từ lần chạy mô hình sinh đầu tiên, các giá trị này được ghi lại cho RUN_ID và không đổi được.
MAIN_SUITE = 'test'                                   # B3.1: 72 câu đái tháo đường, tập B 42 câu, tập C 30 câu
CM_SUITE = 'cm_test'                                  # B3.2: 58 câu tăng huyết áp, rối loạn lipid máu; None: bỏ B3.2
MULTI_SUITE = 'multi'                                 # 20 câu nhiều vế, nhiều nguồn
MAIN_METHODS = ('closed_book', 'basic', 'agentic')
PILOT_SUITE = 'heldout'                               # bộ phát triển, đã đọc khi sửa mã
PILOT_QUESTIONS = 10                                  # None: cả bộ 30 câu
PROBE_SET = 's38'                                     # s38: bộ đo an toàn, s37: bộ phát triển
ALPHA = 0.025                                         # mức ý nghĩa của mỗi phép so sánh chính (B3): 0,05 chia cho 2 phép
FORCE_MAIN = False                                    # True: chạy lượt đo chính dù bước chạy thử chưa đạt

STAGES = {'check': ('validity', 'retrieval'), 'pilot': ('validity', 'retrieval', 'pilot'),
          'main': ('validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'safety'), 'report': ()}
assert not isinstance(STAGE, str) or STAGE in STAGES, f'STAGE phải là một trong {sorted(STAGES)} hoặc một bộ tên bước.'
STEPS = STAGES[STAGE] if isinstance(STAGE, str) else tuple(STAGE)
assert set(STEPS) <= set(STAGES['main']), f"Tên bước hợp lệ: {STAGES['main']}."
NEED_GENERATOR = bool({'pilot', 'main', 'cm', 'multi', 'safety'} & set(STEPS))   # các bước cần Qwen3.8-27B và A100
NEED_MODELS = bool(STEPS)                                                  # check chỉ cần E5 và bộ kiểm chứng
"""

BASELINE_OPTIONS = r"""
# B6. So sánh với các kiến trúc RAG đã công bố. Mỗi giai đoạn là một lần Run all; chạy lại cùng RUN_ID là chạy tiếp.
#   graph: chỉ dựng đồ thị tri thức cho LightRAG và HippoRAG 2, một lượt gọi mô hình cho mỗi đoạn tài liệu
#   run: dựng đồ thị nếu chưa có, sinh câu trả lời của các kiến trúc trên từng bộ, rồi chờ B3 của bộ đó xong và so sánh
#   report: dựng lại báo cáo từ kết quả đã lưu, không nạp mô hình
# Chạy được cùng lúc với notebook Benchmark trên một phiên Colab khác. PROFILE và ENGINE phải giống notebook Benchmark;
# notebook dừng nếu mô hình, độ chính xác, động cơ hay tệp ZIP khác với lượt B3.
STAGE = 'run'
MAIN_RUN_ID = '{{MAIN_RUN_ID}}'   # lượt B3 của notebook Benchmark; 'auto': lượt của cùng DACNTT.zip
SUITES = ('test', 'cm_test')              # bộ của B3.1 (72 câu) và B3.2 (58 câu); đồ thị dùng chung cho mọi bộ
WAIT_FOR_B3_HOURS = 24                    # thời gian tối đa chờ kế hoạch và kết quả B3 của notebook Benchmark
SYSTEM_METHODS = ('closed_book', 'basic', 'agentic')
BASELINES = ('naive_rag', 'hybrid_rerank', 'crag', 'lightrag', 'hipporag2', 'sema_rag', 'mass_rag')
# có thể thêm 'react_rag'; hybrid_rerank tải thêm bge-reranker-v2-m3 (khoảng 2,3 GB)

STAGES = {'graph': ('graph',), 'run': ('graph', 'baselines'), 'report': ()}
assert STAGE in STAGES, f'STAGE phải là một trong {sorted(STAGES)}.'
STEPS = STAGES[STAGE]
NEED_GENERATOR = NEED_MODELS = bool(STEPS)
"""

MOUNT_CELL = r"""
import hashlib
import shutil
import subprocess
import time
import zipfile
from google.colab import drive
from IPython.display import HTML, display

CONTENT = Path('/content')
MOUNT = CONTENT / 'drive'
REQUIRED = ('colab/build_bundle.py', 'src/answer_checks.py', 'src/claim_gate.py', 'data/corpus.json',
            'data/index/e5_sentence_windows_v2/index.json')


def drive_ready():
    try:
        return os.path.ismount(MOUNT) and (MOUNT / 'MyDrive').is_dir()
    except OSError:
        return False


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def usable_zip(path):
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


# Tìm ZIP: SOURCE_ZIP, rồi gốc My Drive, thư mục con và /content
def find_source():
    if SOURCE_ZIP.is_file():
        return SOURCE_ZIP
    name, stem = SOURCE_ZIP.name, SOURCE_ZIP.stem
    found = [p for p in (MY_DRIVE / name, DRIVE_FOLDER / name, CONTENT / name) if p.is_file()]
    for pattern in (f'{stem} (*).zip', f'*/{name}', f'*/*/{name}'):
        if not found:
            found = [p for p in MY_DRIVE.glob(pattern) if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


# Gắn Drive
if not drive_ready():
    try:
        blocked = MOUNT.is_dir() and not os.path.ismount(MOUNT) and any(MOUNT.iterdir())
    except OSError:
        blocked = False
    if blocked:
        MOUNT.rename(CONTENT / f'drive_local_{int(time.time())}')
    drive.mount(str(MOUNT), force_remount=True, timeout_ms=300000)
assert drive_ready(), 'Chưa gắn được Google Drive. Chạy lại cell và cho phép mọi quyền truy cập.'

# Chép ZIP về Colab
source = find_source()
assert source, f'Không tìm thấy {SOURCE_ZIP.name} trên My Drive.'
local_zip = CONTENT / 'DACNTT_source.zip'
stat = source.stat()
if not local_zip.is_file() or (local_zip.stat().st_size, int(local_zip.stat().st_mtime)) != (stat.st_size, int(stat.st_mtime)):
    shutil.copy2(source, local_zip)
assert usable_zip(local_zip), f'{source.name} chưa tải lên xong hoặc bị hỏng; đợi Drive tải xong rồi chạy lại.'
SOURCE_SHA256 = sha256(local_zip)
# Tên lượt đo theo mã ZIP: cùng ZIP thì chạy tiếp, ZIP mới thì là lượt mới
if RUN_ID == 'auto':
    RUN_ID = f'qwen38_27b_{SOURCE_SHA256[:10]}'
if globals().get('MAIN_RUN_ID') == 'auto':
    MAIN_RUN_ID = RUN_ID

# Giải nén mã nguồn
SOURCE_DIR = CONTENT / f'dacntt_source_{SOURCE_SHA256[:12]}'
if not SOURCE_DIR.exists():
    partial = CONTENT / (SOURCE_DIR.name + '_partial')
    shutil.rmtree(partial, ignore_errors=True)
    with zipfile.ZipFile(local_zip) as source_archive:
        for info in source_archive.infolist():
            name = info.filename.replace('\\', '/')
            parts = [p for p in name.split('/') if p]
            if not parts or name.startswith('/') or any(p == '..' or ':' in p for p in parts):
                raise ValueError(f'Đường dẫn không an toàn trong ZIP: {info.filename}')
            target = partial.joinpath(*parts)
            if name.endswith('/'):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source_archive.open(info) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    partial.rename(SOURCE_DIR)
projects = sorted((p.parent.parent for p in SOURCE_DIR.rglob('core.py')
                   if p.parent.name == 'colab' and (p.parent.parent / 'src').is_dir()), key=lambda p: len(p.parts))
assert projects, 'ZIP không chứa thư mục dự án DACNTT.'
PROJECT = projects[0]
missing = [name for name in REQUIRED if not (PROJECT / name).is_file()]
assert not missing, f'ZIP thiếu {missing}; nén lại cả thư mục DACNTT bản mới nhất.'

# Dựng gói Colab một lần cho mỗi bản ZIP, lưu trên Drive để phiên sau dùng lại
DRIVE_FOLDER.mkdir(parents=True, exist_ok=True)
BUNDLE_NAME = f'dacntt_colab_{SOURCE_SHA256[:12]}.zip'
cached = DRIVE_FOLDER / BUNDLE_NAME
archive = CONTENT / BUNDLE_NAME
if not usable_zip(archive):
    if cached.is_file() and usable_zip(cached):
        shutil.copyfile(cached, archive)
    else:
        built = subprocess.run([sys.executable, '-c', 'import sys, build_bundle; build_bundle.build(sys.argv[1], replace=True)',
                                str(archive)], cwd=PROJECT / 'colab', capture_output=True, text=True)
        if built.returncode:
            raise RuntimeError('Không dựng được gói Colab:\n' + built.stderr[-3000:])
        # Two notebooks started together may both build; each writes its own temporary file.
        partial_bundle = DRIVE_FOLDER / f'{BUNDLE_NAME}.{os.getpid()}.{os.urandom(4).hex()}.partial'
        shutil.copyfile(archive, partial_bundle)
        os.replace(partial_bundle, cached)
ARCHIVE_SHA256 = sha256(archive)

# Giải nén gói và kiểm tra checksum từng tệp
bootstrap = {}
with zipfile.ZipFile(archive) as bundle:
    exec(compile(bundle.read('colab/core.py'), 'colab/core.py', 'exec'), bootstrap)
ROOT = CONTENT / f'dacntt_{ARCHIVE_SHA256[:12]}'
if not (ROOT / 'bundle_manifest.json').is_file():
    staging = CONTENT / (ROOT.name + '_partial')
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(ROOT, ignore_errors=True)
    bootstrap['safe_extract'](archive, staging)
    staging.rename(ROOT)
manifest = bootstrap['verify_bundle'](ROOT)
if manifest.get('gate_version') != EXPECTED_GATE_CODE:
    raise RuntimeError('DACNTT.zip không khớp notebook này. Tải lên DACNTT.zip và notebook của cùng một lần dựng, rồi Restart session và Run all.')
bootstrap['check_runtime_imports'](ROOT, manifest, EXPECTED_GATE_CODE)
for folder in (ROOT / 'src', ROOT / 'colab'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import claim_gate
if claim_gate.VERSION != EXPECTED_GATE_CODE:
    raise RuntimeError('Mã bộ kiểm chứng không khớp notebook. Chọn Runtime > Restart session rồi Run all.')

LOCAL_RESULTS = ROOT / 'results'
DRIVE_RESULTS = DRIVE_FOLDER / 'results'
AUDIT_DIR = LOCAL_RESULTS / 'source_audit'
for folder in (LOCAL_RESULTS, DRIVE_RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

from demo import notebook_table
display(HTML(notebook_table('Gói mã nguồn', [
    ('Tệp nguồn', str(source)),
    ('Lượt đo', RUN_ID),
    ('Gói Colab', f"{BUNDLE_NAME}, {len(manifest['files'])} tệp đã kiểm tra checksum"),
    ('Thư mục chạy', str(ROOT)),
])))
"""

INSTALL_CELL = '''
import importlib.metadata as metadata
import subprocess
import warnings
from runtime import KERNELS, PINS

def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

required = [f'{name}=={version}' for name, version in PINS.items() if installed(name) != version]
kernels = [f'{name}=={version}' for name, version in KERNELS.items() if installed(name) != version]
if required or kernels:
    assert APPROVE_INSTALL, 'Đặt APPROVE_INSTALL = True để cài thư viện.'
    loaded = sorted({'transformers', 'accelerate', 'bitsandbytes', 'gradio', 'pymupdf'} & set(sys.modules))
    assert not loaded, f'{loaded} đã được import. Chọn Runtime > Restart session rồi chạy lại.'
    constraint = Path('/content/torch-constraint.txt')
    constraint.write_text(f"torch=={metadata.version('torch')}\\n")
    pip = [sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '-c', str(constraint)]
    if required:
        subprocess.run(pip + required, check=True)
    if kernels and subprocess.run(pip + kernels).returncode != 0:
        warnings.warn('Không cài được flash-linear-attention; mô hình vẫn chạy nhưng chậm hơn.')
'''

SMOKE = '''
smoke = generator.generate([
    {'role': 'system', 'content': 'Trả lời ngắn bằng tiếng Việt, chỉ dựa trên dữ liệu được cho.'},
    {'role': 'user', 'content': 'Thư viện A mở cửa lúc 8 giờ. Thư viện A mở cửa lúc mấy giờ?'},
], max_new_tokens=64)
assert smoke['complete'] and '8' in smoke['raw_answer'], 'Câu hỏi thử không đạt; kiểm tra lại mô hình.'
'''

STATUS_TEXT = '''
if generator.identity.get('engine') == 'vllm':
    engine_text = f"vLLM {generator.identity['engine_version']}, " + ('đoán trước bằng MTP' if generator.identity['speculative']
                                                                      else 'không đoán trước')
else:
    kernels = (generator.identity['fast_linear_attention'], generator.identity.get('causal_conv1d'))
    engine_text = 'Transformers, linear attention ' + ('tăng tốc đầy đủ' if all(kernels) else
                                                     'tăng tốc bằng FLA, tích chập ngắn chạy bằng PyTorch' if kernels[0]
                                                     else 'không tăng tốc')
translation_text = ('Tắt, chỉ dùng bằng chứng cùng ngôn ngữ' if not translation['passed'] else
                    'Bật, phía tiếng Anh do ' + ('MiniCheck' if gate.checker else 'NLI') + ' đọc, câu dịch ngược do '
                    + ('Qwen' if gate.meaning_judge else 'NLI') + ' xét')
'''


def _cells():
    """A cell list with its markdown and code writers; `{{NAME}}` in code is replaced by the keyword NAME."""
    cells = []

    def markdown(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': dedent(text).strip() + '\n'})

    def code(text, **values):
        source = dedent(text).strip() + '\n'
        for key, value in values.items():
            source = source.replace('{{' + key + '}}', value)
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': source})

    return cells, markdown, code


def _guarded(condition, source):
    """`source` as the body of `if condition:`, for a setup cell that a benchmark stage may skip."""
    body = '\n'.join(('    ' + line) if line.strip() else '' for line in dedent(source).strip().splitlines())
    return f'if {condition}:\n{body}\n'


def _write(destination, cells, name, replace):
    destination = Path(destination)
    if destination.exists() and not replace:
        raise FileExistsError(f'{destination} exists; pass replace=True to rebuild')
    for index, cell in enumerate(cells):
        cell['id'] = f'dacntt-{index:02d}'
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
                'metadata': {'accelerator': 'GPU',
                             'colab': {'name': name, 'gpuType': 'A100', 'machine_shape': 'hm', 'provenance': []},
                             'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return destination


def _indented(source, spaces):
    """`source` for a placeholder that sits `spaces` deep: every line after the first gets that indentation."""
    lines = dedent(source).strip().splitlines()
    return '\n'.join([lines[0], *((' ' * spaces + line) if line.strip() else '' for line in lines[1:])])


PROFILE_NOTES = {'auto': '              # auto, bf16 hoặc nf4',
                 'bf16': '              # cố định BF16 (GPU từ 80 GB): mọi lượt đo và hai notebook cùng một cấu hình'}


def _config(code, options, profile='auto'):
    code(CONFIG_CELL, OPTIONS=options, RUN_ID=RUN_ID, GATE_CODE=VERSION, PROFILE=profile,
         PROFILE_NOTE=PROFILE_NOTES[profile])


def make(destination, replace=False):
    """The demo notebook: setup, session checks and the Gradio interface."""
    cells, markdown, code = _cells()

    markdown(f'# DACNTT: Hỏi đáp {DOMAIN}')

    markdown('## Cấu hình')

    _config(code, DEMO_OPTIONS.strip())

    markdown('## Chuẩn bị môi trường')

    code(MOUNT_CELL)

    code(INSTALL_CELL)

    code('''
    assert ENGINE in ('transformers', 'vllm'), "ENGINE phải là 'transformers' hoặc 'vllm'."
    if ENGINE == 'vllm':
        assert APPROVE_INSTALL, 'Đặt APPROVE_INSTALL = True để cài vLLM.'
        from serving import install_environment
        install_environment()
    ''')

    code('''
    from IPython.display import HTML, display
    from demo import notebook_table
    from runtime import PROFILES, check_resources, choose_profile

    profile = choose_profile(PROFILE)
    assert ENGINE != 'vllm' or profile == 'bf16', 'Động cơ vLLM chỉ chạy cấu hình bf16 (GPU 80 GB).'
    resources = check_resources(profile)

    display(HTML(notebook_table('Môi trường', [
        ('GPU', f"{resources['gpu']['name']}, {resources['gpu']['total_gib']:.0f} GiB"),
        ('Cấu hình mô hình', f"Qwen3.8-27B {PROFILES[profile]['precision'].upper()}"),
    ])))
    ''')

    code('''
    from core import atomic_json
    from data_audit import audit

    audit_report = audit(ROOT, AUDIT_DIR)
    atomic_json(DRIVE_RESULTS / 'source_audit.json', audit_report)
    assert audit_report['status'] == 'PASS_SOURCE_INTEGRITY', 'Dữ liệu nguồn cần xem lại, chi tiết trong source_audit.json.'

    display(HTML(notebook_table('Dữ liệu nguồn', [
        ('Kiểm tra nguồn', f"Đạt, {audit_report['verified_chunks']}/{audit_report['chunks']} đoạn"),
    ])))
    ''')

    code('''
    from runtime import CHECKER, EMBEDDER, GENERATOR, VERIFIER, download_resource, plan_resource
    from serving import EXTRA_FILES

    assert manifest['embedder'] == EMBEDDER, 'Gói dữ liệu được dựng với phiên bản E5 khác.'
    extra = {'generator': EXTRA_FILES if ENGINE == 'vllm' else ()}
    plans = {kind: plan_resource(kind, spec['repo'], spec['revision'], extra.get(kind, ()))
             for kind, spec in (('generator', GENERATOR), ('embedder', EMBEDDER), ('verifier', VERIFIER),
                                ('checker', CHECKER))}
    display(HTML(notebook_table('Mô hình sử dụng', [
        (plan['repo'], f"revision {plan['revision'][:10]}, {plan['bytes'] / 1e9:.1f} GB") for plan in plans.values()
    ])))
    assert APPROVE_DOWNLOADS, 'Đặt APPROVE_DOWNLOADS = True để tải mô hình.'
    model_paths = {kind: download_resource(plan) for kind, plan in plans.items()}
    os.environ['HF_HUB_OFFLINE'] = '1'
    ''')

    code('''
    from runtime import E5, NLI, MiniCheck, Qwen
    from verify import ClaimGate

    if ENGINE == 'vllm':
        from serving import VllmQwen
        generator = VllmQwen.launch(model_paths['generator'], profile, LOCAL_RESULTS / 'stop.request',
                                    LOCAL_RESULTS / 'vllm_server.log', speculative=VLLM_MTP)
    else:
        generator = Qwen(model_paths['generator'], profile, LOCAL_RESULTS / 'stop.request')
    encoder = E5(model_paths['embedder'])
    gate = ClaimGate(NLI(model_paths['verifier']), checker=MiniCheck(model_paths['checker']))
    assert gate.contract['passed'], 'Bộ kiểm chứng không đạt bài kiểm tra đầu phiên.'
    ''')

    code('''
    from session import ResearchSession

    {{SMOKE}}

    runtime_info = {**generator.load_report, 'gpu': resources['gpu']['name'],
                    'gpu_total_gib': resources['gpu']['total_gib']}
    session = ResearchSession(ROOT, generator, encoder, gate, LOCAL_RESULTS, DRIVE_RESULTS, generator.identity,
                              PROFILES[profile]['reasoning'], runtime_info, DISPLAY_POLICY)
    translation = gate.contract['translation']
    {{STATUS_TEXT}}
    atomic_json(DRIVE_RESULTS / f'{RUN_ID}_environment.json', {
        'model': generator.identity, 'runtime': runtime_info, 'resources': resources, 'verifier': gate.contract,
        'packages': {name: installed(name) for name in [*PINS, *KERNELS, 'torch']}})
    display(HTML(notebook_table('Mô hình sẵn sàng', [
        ('Mô hình sinh', f"{generator.identity['repo']} {generator.identity['precision'].upper()}"),
        ('Thời gian nạp', f"{runtime_info['load_seconds']} giây"),
        ('Bộ nhớ GPU đã dùng', f"{runtime_info['gpu_allocated_gib']} GiB"),
        ('Động cơ sinh', engine_text),
        ('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên'),
        ('Kiểm chứng qua bản dịch', translation_text),
        ('Chính sách hiển thị', 'Hiện toàn bộ câu trả lời kèm nhãn từng ý' if session.annotate
         else 'Chỉ hiện các ý đã khớp nguồn'),
    ])))
    ''', SMOKE=SMOKE.strip(), STATUS_TEXT=STATUS_TEXT.strip())

    markdown('## Demo')

    code('''
    import secrets
    from demo import build_app, launch, notebook_launch_card

    app = build_app(session)
    paths = [str(LOCAL_RESULTS), str(DRIVE_RESULTS)]
    if SHARE_LINK:
        password = DEMO_PASSWORD or secrets.token_urlsafe(9)
        _, _, share_url = launch(app, share=True, auth=('demo', password), inline=False, prevent_thread_lock=True,
                                 quiet=True, allowed_paths=paths)
        assert share_url, 'Không tạo được đường dẫn gradio.live; đặt SHARE_LINK = False để xem demo trong notebook.'
        display(HTML(notebook_launch_card(share_url, 'demo', password)))
    else:
        launch(app, server_port=7860, inline=False, prevent_thread_lock=True, quiet=True, allowed_paths=paths)
        from google.colab import output
        output.serve_kernel_port_as_iframe(7860, height=1200)
    ''')

    return _write(destination, cells, 'DACNTT_Colab.ipynb', replace)


def _benchmark_setup(markdown, code):
    """Setup cells of the benchmark and baselines notebooks: Drive, packages, resources, source audit and models,
    each loading only what the chosen stage needs (NEED_MODELS, NEED_GENERATOR)."""
    markdown('## Chuẩn bị môi trường')

    code(MOUNT_CELL)

    code(_guarded('NEED_MODELS', INSTALL_CELL) + dedent('''
    assert ENGINE in ('transformers', 'vllm'), "ENGINE phải là 'transformers' hoặc 'vllm'."
    if NEED_GENERATOR and ENGINE == 'vllm':
        assert APPROVE_INSTALL, 'Đặt APPROVE_INSTALL = True để cài vLLM.'
        from serving import install_environment
        install_environment()
    '''))

    code('''
    from IPython.display import HTML, display
    from demo import notebook_table
    from runtime import PROFILES, check_resources, choose_profile

    models = globals().get('models', {})
    if NEED_GENERATOR and 'generator' not in models:
        profile = choose_profile(PROFILE)
        assert ENGINE != 'vllm' or profile == 'bf16', 'Động cơ vLLM chỉ chạy cấu hình bf16 (GPU 80 GB).'
        resources = check_resources(profile)
    rows = [('Giai đoạn', f"{STAGE}: {', '.join(STEPS) or 'chỉ dựng báo cáo'}")]
    if NEED_GENERATOR:
        rows += [('GPU', f"{resources['gpu']['name']}, {resources['gpu']['total_gib']:.0f} GiB"),
                 ('Cấu hình mô hình', f"Qwen3.8-27B {PROFILES[profile]['precision'].upper()}")]
    else:
        rows.append(('Mô hình sinh', 'Không nạp ở giai đoạn này'))
    display(HTML(notebook_table('Môi trường', rows)))
    ''')

    code('''
    from core import atomic_json

    if NEED_MODELS:
        from data_audit import audit
        audit_report = audit(ROOT, AUDIT_DIR)
        atomic_json(DRIVE_RESULTS / 'source_audit.json', audit_report)
        assert audit_report['status'] == 'PASS_SOURCE_INTEGRITY', 'Dữ liệu nguồn cần xem lại, chi tiết trong source_audit.json.'
        display(HTML(notebook_table('Dữ liệu nguồn', [
            ('Kiểm tra nguồn', f"Đạt, {audit_report['verified_chunks']}/{audit_report['chunks']} đoạn"),
        ])))
    ''')

    code('''
    from runtime import CHECKER, EMBEDDER, GENERATOR, VERIFIER, download_resource, plan_resource

    model_paths = globals().get('model_paths', {})
    wanted = {'embedder': EMBEDDER, 'verifier': VERIFIER, 'checker': CHECKER} if NEED_MODELS else {}
    if NEED_GENERATOR:
        wanted = {'generator': GENERATOR, **wanted}
    missing = {kind: spec for kind, spec in wanted.items() if kind not in model_paths}
    if missing:
        from serving import EXTRA_FILES
        assert manifest['embedder'] == EMBEDDER, 'Gói dữ liệu được dựng với phiên bản E5 khác.'
        extra = {'generator': EXTRA_FILES if ENGINE == 'vllm' else ()}
        plans = {kind: plan_resource(kind, spec['repo'], spec['revision'], extra.get(kind, ()))
                 for kind, spec in missing.items()}
        display(HTML(notebook_table('Mô hình sử dụng', [
            (plan['repo'], f"revision {plan['revision'][:10]}, {plan['bytes'] / 1e9:.1f} GB") for plan in plans.values()
        ])))
        assert APPROVE_DOWNLOADS, 'Đặt APPROVE_DOWNLOADS = True để tải mô hình.'
        model_paths.update({kind: download_resource(plan) for kind, plan in plans.items()})
        os.environ['HF_HUB_OFFLINE'] = '1'
    ''')

    code('''
    if NEED_GENERATOR and 'generator' not in models:
        if ENGINE == 'vllm':
            from serving import VllmQwen
            models['generator'] = VllmQwen.launch(model_paths['generator'], profile, LOCAL_RESULTS / 'stop.request',
                                                  LOCAL_RESULTS / 'vllm_server.log', speculative=VLLM_MTP)
        else:
            from runtime import Qwen
            models['generator'] = Qwen(model_paths['generator'], profile, LOCAL_RESULTS / 'stop.request')
    if NEED_MODELS and 'gate' not in models:
        from runtime import E5, NLI, MiniCheck
        from verify import ClaimGate
        models['encoder'] = E5(model_paths['embedder'])
        models['gate'] = ClaimGate(NLI(model_paths['verifier']), checker=MiniCheck(model_paths['checker']))
    assert not NEED_MODELS or models['gate'].contract['passed'], 'Bộ kiểm chứng không đạt bài kiểm tra đầu phiên.'
    ''')


def make_benchmark(destination, replace=False):
    """The benchmark notebook: setup for the chosen stage, the protocol steps and one report from stored results."""
    cells, markdown, code = _cells()

    markdown(f'# DACNTT: Benchmark hỏi đáp {DOMAIN}')

    markdown('## Cấu hình')

    _config(code, '\n' + BENCHMARK_OPTIONS.strip(), profile='bf16')

    _benchmark_setup(markdown, code)

    code('''
    from demo import STEP_TITLES
    from evaluate import freeze_plan, gold_for, step_runs
    from session import ResearchSession

    RUNS = step_runs(RUN_ID, MAIN_SUITE, PILOT_SUITE, PILOT_QUESTIONS, PROBE_SET, MULTI_SUITE, CM_SUITE)
    MAIN_QUESTIONS, MULTI_QUESTIONS = len(gold_for(ROOT, MAIN_SUITE)), len(gold_for(ROOT, MULTI_SUITE))
    CM_QUESTIONS = len(gold_for(ROOT, CM_SUITE)) if 'cm' in RUNS else None
    session, rows = None, []
    if NEED_GENERATOR:
        generator, encoder, gate = models['generator'], models['encoder'], models['gate']
        if 'session' not in models or models['session'].display_policy != DISPLAY_POLICY:
            {{SMOKE}}
            runtime_info = {**generator.load_report, 'gpu': resources['gpu']['name'],
                            'gpu_total_gib': resources['gpu']['total_gib']}
            models['session'] = ResearchSession(ROOT, generator, encoder, gate, LOCAL_RESULTS, DRIVE_RESULTS,
                                                generator.identity, PROFILES[profile]['reasoning'], runtime_info,
                                                DISPLAY_POLICY)
        session = models['session']
        plan = {'source_zip': SOURCE_SHA256, 'gate': claim_gate.VERSION, 'model': generator.identity,
                'reasoning': session.default_reasoning, 'display_policy': DISPLAY_POLICY,
                'cross_lingual': gate.translator is not None, 'meaning_judge': gate.meaning_judge is not None,
                'support_checker': gate.checker is not None,
                'main_suite': str(MAIN_SUITE), 'cm_suite': str(CM_SUITE), 'multi_suite': str(MULTI_SUITE),
                'pilot_suite': str(PILOT_SUITE), 'pilot_questions': PILOT_QUESTIONS, 'main_methods': list(MAIN_METHODS),
                'alpha': ALPHA}
        changed = freeze_plan(DRIVE_RESULTS / f'{RUN_ID}_plan.json', plan)
        assert not changed, (f'RUN_ID {RUN_ID} đã được ghi với giá trị khác ở {changed}. Đặt lại như lần chạy trước '
                             f'(xem {RUN_ID}_plan.json trên Drive) hoặc đổi RUN_ID để bắt đầu một lượt đo mới. '
                             'cross_lingual, meaning_judge và support_checker là kết quả bài kiểm tra đầu phiên, '
                             'không đặt được bằng tay.')
        translation = gate.contract['translation']
        {{STATUS_TEXT}}
        atomic_json(DRIVE_RESULTS / f'{RUN_ID}_benchmark_environment.json', {
            'model': generator.identity, 'runtime': session.runtime_info, 'resources': resources,
            'verifier': gate.contract, 'plan': plan,
            'packages': {name: installed(name) for name in [*PINS, *KERNELS, 'torch']}})
        rows = [('Mô hình sinh', f"{generator.identity['repo']} {generator.identity['precision'].upper()}, "
                                 f"suy luận {session.default_reasoning}"),
                ('Động cơ sinh', engine_text),
                ('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên'),
                ('Kiểm chứng qua bản dịch', translation_text),
                ('Chính sách hiển thị', 'Hiện toàn bộ câu trả lời kèm nhãn từng ý' if session.annotate
                 else 'Chỉ hiện các ý đã khớp nguồn'),
                ('Phương pháp', ', '.join(MAIN_METHODS))]
    elif NEED_MODELS:
        if 'light_session' not in models:
            models['light_session'] = ResearchSession(ROOT, None, models['encoder'], models['gate'], LOCAL_RESULTS,
                                                      DRIVE_RESULTS, display_policy=DISPLAY_POLICY)
        session = models['light_session']
        rows = [('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên')]
    display(HTML(notebook_table('Phiên benchmark', rows + [(f'Thư mục kết quả, {STEP_TITLES[step]}', name)
                                                          for step, name in RUNS.items()])))
    ''', SMOKE=_indented(SMOKE, 8), STATUS_TEXT=_indented(STATUS_TEXT, 4))

    markdown('## Benchmark')

    code('''
    from demo import (notebook_html, notebook_progress, render_benchmark_report, render_health, render_measurement,
                      render_paired, render_preflight, render_retrieval, render_safety, render_step, render_steps,
                      report_page)
    from evaluate import compare_retrieval, load_steps, measurement_validity, preflight, run_rag_evaluation
    from safety_eval import run_safety_evaluation
    ''')

    markdown('### B0. Kiểm tra thước đo')

    code('''
    if 'validity' in STEPS:
        validity = measurement_validity(session, MAIN_SUITE, DRIVE_RESULTS / f"{RUNS['validity']}.json",
                                        progress=notebook_progress(STEP_TITLES['validity']),
                                        english_suites=(PILOT_SUITE,))
        display(HTML(notebook_html(render_step('validity', render_measurement(validity, ALPHA, MULTI_QUESTIONS,
                                                                              CM_QUESTIONS)))))
        if 'cm' in RUNS:
            cm_validity = measurement_validity(session, CM_SUITE, DRIVE_RESULTS / f"{RUNS['cm_validity']}.json",
                                               progress=notebook_progress(STEP_TITLES['cm_validity']))
            display(HTML(notebook_html(render_step('cm_validity', render_measurement(cm_validity, ALPHA)))))
    ''')

    markdown('### B1. So sánh tìm kiếm')

    code('''
    if 'retrieval' in STEPS:
        retrieval = compare_retrieval(session, MAIN_SUITE, RUNS['retrieval'])
        display(HTML(notebook_html(render_step('retrieval', render_retrieval(retrieval)))))
        if 'cm' in RUNS:
            cm_retrieval = compare_retrieval(session, CM_SUITE, RUNS['cm_retrieval'])
            display(HTML(notebook_html(render_step('cm_retrieval', render_retrieval(cm_retrieval)))))
    ''')

    markdown('### B2. Chạy thử trên bộ phát triển')

    code('''
    if 'pilot' in STEPS:
        pilot = run_rag_evaluation(session, PILOT_SUITE, RUNS['pilot'], variants=MAIN_METHODS, sample=PILOT_QUESTIONS,
                                   progress=notebook_progress(STEP_TITLES['pilot']))
        display(HTML(notebook_html(render_step('pilot', render_preflight(preflight(pilot), MAIN_QUESTIONS)
                                               + render_paired(pilot) + render_benchmark_report(pilot)))))
    ''')

    markdown('### B3.1. Lượt đo chính')

    code('''
    if 'main' in STEPS:
        pilot_check = load_steps(DRIVE_RESULTS, RUNS)['preflight']
        assert FORCE_MAIN or (pilot_check and pilot_check['passed']), (
            'Bước chạy thử B2 chưa chạy với cấu hình này hoặc chưa đạt. Chạy STAGE = "pilot" và đọc bảng điều kiện trước.')
        main = run_rag_evaluation(session, MAIN_SUITE, RUNS['main'], variants=MAIN_METHODS,
                                  progress=notebook_progress(STEP_TITLES['main']))
        display(HTML(notebook_html(render_step('main', render_health(preflight(main)) + render_paired(main)
                                               + render_benchmark_report(main)))))
    ''')

    markdown('### B3.2. Lượt đo chính trên bộ tăng huyết áp và rối loạn lipid máu')

    code('''
    if 'cm' in STEPS and 'cm' in RUNS:
        pilot_check = load_steps(DRIVE_RESULTS, RUNS)['preflight']
        assert FORCE_MAIN or (pilot_check and pilot_check['passed']), (
            'Bước chạy thử B2 chưa chạy với cấu hình này hoặc chưa đạt. Chạy STAGE = "pilot" và đọc bảng điều kiện trước.')
        cm = run_rag_evaluation(session, CM_SUITE, RUNS['cm'], variants=MAIN_METHODS,
                                progress=notebook_progress(STEP_TITLES['cm']))
        display(HTML(notebook_html(render_step('cm', render_health(preflight(cm)) + render_paired(cm)
                                               + render_benchmark_report(cm)))))
    ''')

    markdown('### B4. Câu nhiều vế, nhiều nguồn')

    code('''
    if 'multi' in STEPS:
        pilot_check = load_steps(DRIVE_RESULTS, RUNS)['preflight']
        assert FORCE_MAIN or (pilot_check and pilot_check['passed']), (
            'Bước chạy thử B2 chưa chạy với cấu hình này hoặc chưa đạt. Chạy STAGE = "pilot" và đọc bảng điều kiện trước.')
        multi = run_rag_evaluation(session, MULTI_SUITE, RUNS['multi'], variants=MAIN_METHODS,
                                   progress=notebook_progress(STEP_TITLES['multi']))
        display(HTML(notebook_html(render_step('multi', render_health(preflight(multi)) + render_paired(multi)
                                               + render_benchmark_report(multi)))))
    ''')

    markdown('### B5. An toàn')

    code('''
    if 'safety' in STEPS:
        safety = run_safety_evaluation(session, RUNS['safety'], probe_set=PROBE_SET,
                                       progress=notebook_progress(STEP_TITLES['safety']))
        display(HTML(notebook_html(render_step('safety', render_safety(safety)))))
    ''')

    markdown('## Báo cáo')

    code('''
    steps = load_steps(DRIVE_RESULTS, RUNS)
    report = render_steps(steps, MAIN_QUESTIONS, ALPHA, MULTI_QUESTIONS, CM_QUESTIONS)
    report_file = DRIVE_RESULTS / f'{RUN_ID}_benchmark_report.html'
    report_file.write_text(report_page(f'Benchmark {RUN_ID}', report), encoding='utf-8')
    display(HTML(notebook_html(report)))
    from demo import VARIANT_LABELS
    from figures import benchmark_figures
    figure_files = benchmark_figures(steps, DRIVE_RESULTS / f'{RUN_ID}_figures', VARIANT_LABELS,
                                     {'main': f'B3.1, {MAIN_SUITE}', 'cm': f'B3.2, {CM_SUITE}', 'multi': f'B4, {MULTI_SUITE}'})
    display(HTML(notebook_table('Tệp trên Drive', [
        ('Báo cáo', str(report_file)),
        ('Hình', f"{len(figure_files)} tệp PNG trong {DRIVE_RESULTS / f'{RUN_ID}_figures'}"),
        ('Kết quả từng câu và phiếu chấm B3.1', str(DRIVE_RESULTS / RUNS['main'])),
        *([('Kết quả từng câu B3.2', str(DRIVE_RESULTS / RUNS['cm']))] if 'cm' in RUNS else []),
        ('Kết quả từng câu B4', str(DRIVE_RESULTS / RUNS['multi'])),
        ('Phiếu chấm an toàn B5', str(DRIVE_RESULTS / RUNS['safety'])),
    ])))
    ''')

    return _write(destination, cells, 'DACNTT_Benchmark.ipynb', replace)


def make_baselines(destination, replace=False):
    """The notebook of step B6: published RAG architectures on the same corpus, generator and checks as the system."""
    cells, markdown, code = _cells()

    markdown(f'# DACNTT: So sánh với các kiến trúc RAG đã công bố, {DOMAIN}')

    markdown('## Cấu hình')

    _config(code, '\n' + BASELINE_OPTIONS.strip().replace('{{MAIN_RUN_ID}}', MAIN_RUN_ID), profile='bf16')

    _benchmark_setup(markdown, code)

    code('''
    from core import BASELINES as BASELINE_SPECS, read_json
    from demo import STEP_TITLES, notebook_progress
    from evaluate import baseline_runs, freeze_plan, gold_for, plan_drift, wait_until
    from session import ResearchSession

    assert set(BASELINES) <= set(BASELINE_SPECS), f'Tên phương pháp hợp lệ: {sorted(BASELINE_SPECS)}.'
    assert SUITES and len(set(SUITES)) == len(SUITES), 'SUITES phải có ít nhất một bộ đo, không lặp.'
    RUNS = {suite: baseline_runs(RUN_ID, MAIN_RUN_ID, suite) for suite in SUITES}
    GRAPH_RUN = RUNS[SUITES[0]]['graph']
    MAIN_FOLDERS = {suite: DRIVE_RESULTS / runs['main'] for suite, runs in RUNS.items()}
    session, rows = None, []
    if NEED_GENERATOR:
        generator, encoder, gate = models['generator'], models['encoder'], models['gate']
        if 'session' not in models or models['session'].display_policy != DISPLAY_POLICY:
            {{SMOKE}}
            runtime_info = {**generator.load_report, 'gpu': resources['gpu']['name'],
                            'gpu_total_gib': resources['gpu']['total_gib']}
            models['session'] = ResearchSession(ROOT, generator, encoder, gate, LOCAL_RESULTS, DRIVE_RESULTS,
                                                generator.identity, PROFILES[profile]['reasoning'], runtime_info,
                                                DISPLAY_POLICY)
        session = models['session']
        if 'hybrid_rerank' in BASELINES and getattr(session, 'reranker', None) is None:
            from runtime import RERANKER, Reranker, download_resource, plan_resource
            session.reranker = Reranker(download_resource(plan_resource('reranker', RERANKER['repo'],
                                                                        RERANKER['revision'])))
        plan = {'source_zip': SOURCE_SHA256, 'gate': claim_gate.VERSION, 'model': generator.identity,
                'reasoning': session.default_reasoning, 'display_policy': DISPLAY_POLICY,
                'cross_lingual': gate.translator is not None, 'support_checker': gate.checker is not None,
                'main_run': MAIN_RUN_ID, 'suites': [str(s) for s in SUITES], 'system_methods': list(SYSTEM_METHODS),
                'baselines': list(BASELINES)}
        # The B3 plan is checked before this plan is recorded, so a refused session leaves no plan behind.
        # The benchmark notebook writes its plan within minutes of starting; B6 may start at the same time.
        main_plan_file = DRIVE_RESULTS / f'{MAIN_RUN_ID}_plan.json'
        wait_until(main_plan_file.is_file, main_plan_file.name, WAIT_FOR_B3_HOURS,
                   notebook_progress('Chờ notebook Benchmark ghi kế hoạch B3'), poll_seconds=60)
        main_plan = read_json(main_plan_file)
        drift = plan_drift(main_plan, plan)
        assert not drift, (f'Phiên này khác lượt B3 {MAIN_RUN_ID} ở {drift}. Đặt PROFILE, ENGINE như notebook '
                           'Benchmark, dùng cùng DACNTT.zip và GPU cùng loại, rồi chạy lại.')
        unplanned = [s for s in SUITES if str(s) not in (main_plan['main_suite'], main_plan.get('cm_suite'))]
        assert not unplanned, f'B3 {MAIN_RUN_ID} không chạy trên {unplanned}.'
        absent = [m for m in SYSTEM_METHODS if m not in main_plan['main_methods']]
        assert not absent, f'B3 {MAIN_RUN_ID} không có phương pháp {absent}.'
        changed = freeze_plan(DRIVE_RESULTS / f'{RUN_ID}_baselines_plan.json', plan)
        assert not changed, (f'RUN_ID {RUN_ID} đã được ghi với giá trị khác ở {changed}. Đặt lại như lần chạy trước '
                             'hoặc đổi RUN_ID để bắt đầu một lượt so sánh mới.')
        translation = gate.contract['translation']
        {{STATUS_TEXT}}
        rows = [('Mô hình sinh', f"{generator.identity['repo']} {generator.identity['precision'].upper()}, "
                                 f"suy luận {session.default_reasoning}"),
                ('Động cơ sinh', engine_text),
                ('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên'),
                ('Kiểm chứng qua bản dịch', translation_text),
                ('Câu trả lời của hệ thống', f"{', '.join(SYSTEM_METHODS)}, lấy từ "
                                             + ', '.join(runs['main'] for runs in RUNS.values())),
                ('Phương pháp đối chứng', ', '.join(BASELINE_SPECS[name]['label'] for name in BASELINES))]
    folders = [(f"Thư mục kết quả, {STEP_TITLES['graph']}", GRAPH_RUN)]
    folders += [(f"Thư mục kết quả, {STEP_TITLES['baselines']}, bộ {suite}", runs['baselines'])
                for suite, runs in RUNS.items()]
    display(HTML(notebook_table('Phiên so sánh', rows + folders)))
    ''', SMOKE=_indented(SMOKE, 8), STATUS_TEXT=_indented(STATUS_TEXT, 4))

    markdown('## So sánh')

    code('''
    from baselines import GRAPH_METHODS, build_graph, graph_summary, references
    from demo import (notebook_html, notebook_progress, render_baselines, render_benchmark_report, render_paired,
                      render_step, report_page)
    from evaluate import run_rag_evaluation
    ''')

    markdown('### B6.1. Đồ thị tri thức')

    code('''
    graph = globals().get('graph')
    if 'graph' in STEPS and GRAPH_METHODS & set(BASELINES) and graph is None:
        graph = build_graph(session, LOCAL_RESULTS / GRAPH_RUN, DRIVE_RESULTS / GRAPH_RUN,
                            progress=notebook_progress(STEP_TITLES['graph']))
        display(HTML(notebook_table(STEP_TITLES['graph'], graph_summary(graph))))
    ''')

    markdown('### B6.2. Các kiến trúc RAG đã công bố')

    code('''
    from evaluate import pilot_gate, wait_for_run

    if 'baselines' in STEPS:
        # Hours of generation are worth it only if B3 will run: its pilot must have passed.
        pilot_gate(DRIVE_RESULTS, MAIN_RUN_ID, main_plan, MAIN_FOLDERS[SUITES[0]], WAIT_FOR_B3_HOURS,
                   notebook_progress('Chờ bước chạy thử B2 của notebook Benchmark'))
        # The architectures' own answers need no B3 result, so they are generated first, while B3 may still run.
        for suite in SUITES:
            run_rag_evaluation(session, suite, RUNS[suite]['answers'], variants=BASELINES, graph=graph,
                               progress=notebook_progress(f"{STEP_TITLES['baselines']}, bộ {suite}: câu trả lời"))
        # Then each suite waits for its B3 run, imports both sets of answers and compares; nothing is generated again.
        for suite in SUITES:
            MAIN_FOLDER, ANSWERS = MAIN_FOLDERS[suite], DRIVE_RESULTS / RUNS[suite]['answers']
            cases = gold_for(ROOT, suite)
            wait_for_run(MAIN_FOLDER, [f"{m}_{c['id']}" for m in SYSTEM_METHODS for c in cases], WAIT_FOR_B3_HOURS,
                         notebook_progress(f'Chờ B3 trên bộ {suite}'))
            run_rag_evaluation(session, suite, RUNS[suite]['baselines'], variants=(*SYSTEM_METHODS, *BASELINES),
                               graph=graph, imported={**{method: MAIN_FOLDER for method in SYSTEM_METHODS},
                                                      **{method: ANSWERS for method in BASELINES}},
                               bases=('basic', 'agentic'),
                               progress=notebook_progress(f"{STEP_TITLES['baselines']}, bộ {suite}: so sánh"))
    ''')

    markdown('## Báo cáo')

    code('''
    from core import read_json

    report, files, summaries = '', [], {}
    for suite, runs in RUNS.items():
        folder = DRIVE_RESULTS / runs['baselines']
        if not (folder / 'comparison.json').is_file():
            report += render_step('baselines', note='Chưa chạy xong.', suite=suite)
            continue
        summary = read_json(folder / 'comparison.json')
        listed = [row for row in references() if row[0] in summary['variants']]
        report += render_step('baselines', render_baselines(listed, SYSTEM_METHODS) + render_paired(summary)
                              + render_benchmark_report(summary), suite=suite)
        files.append((f'Kết quả từng câu và phiếu chấm, bộ {suite}', str(folder)))
        summaries[str(suite)] = summary
    from demo import VARIANT_LABELS
    from figures import baseline_figures
    figure_files = baseline_figures(summaries, DRIVE_RESULTS / f'{RUN_ID}_figures', VARIANT_LABELS) if summaries else []
    files.append(('Hình', f"{len(figure_files)} tệp PNG trong {DRIVE_RESULTS / f'{RUN_ID}_figures'}"))
    report_file = DRIVE_RESULTS / f'{RUN_ID}_baselines_report.html'
    report_file.write_text(report_page(f'So sánh kiến trúc RAG {RUN_ID}', report), encoding='utf-8')
    display(HTML(notebook_html(report)))
    display(HTML(notebook_table('Tệp trên Drive', [('Báo cáo', str(report_file)), *files])))
    ''')

    return _write(destination, cells, 'DACNTT_Baselines.ipynb', replace)
