"""Generate the sixteen numbered Colab notebooks that build their bundle from DACNTT.zip on My Drive.

make() writes the demo (00), make_benchmark_parts() and make_benchmark_repeats() the three parts of the benchmark
(01a-01c, the protocol steps of docs/BaoCao_Benchmark.docx) and the two parts of each repeat (02a-03b), make_baselines_parts() the three parts of step B6 (04-06), make_scale()
and make_judges() the four Tier 2 notebooks (07-10) and make_report() the run report (11). All share the first two
cells. make_batches() joins the parts into the three shipped benchmark notebooks (01, 02, 03); the parts themselves
are not shipped.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
from textwrap import dedent
from typing import Any, Callable

from dacntt.verification.gate import VERSION
from dacntt.core import DOMAIN

# 'auto' names the run after the source ZIP (see MOUNT_CELL): the same ZIP resumes its run, a new ZIP starts a new one.
RUN_ID = 'auto'
# B3 run whose answers of the system's own methods the baselines notebook labels again and compares with. It must
# come from the same ZIP, so it defaults to the run of this ZIP.
MAIN_RUN_ID = 'auto'

CONFIG_CELL = r"""
from pathlib import Path
import logging
import os
import sys
import time

SESSION_STARTED = time.monotonic()           # mốc tính giới hạn giờ của phiên
MY_DRIVE = Path('/content/drive/MyDrive')
ARCHIVE_NAME = 'DACNTT.zip'
SOURCE_ZIP = MY_DRIVE / ARCHIVE_NAME          # ZIP mã nguồn trên My Drive
DRIVE_FOLDER = MY_DRIVE / 'DACNTT_Colab'      # gói Colab và kết quả

PROFILE = '{{PROFILE}}'{{PROFILE_NOTE}}
ENGINE = 'auto'               # auto: thử vLLM (bf16), lỗi thì dùng Transformers; hoặc 'vllm', 'transformers'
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
# Các mô hình đều công khai và cố định phiên bản nên không cần token Hugging Face; tắt lời nhắc tải không token.
logging.getLogger('huggingface_hub.utils._http').setLevel(logging.ERROR)
"""

DEMO_OPTIONS = r"""
SHARE_LINK = True             # True: đường dẫn gradio.live có mật khẩu; False: xem demo ngay trong notebook
DEMO_PASSWORD = ''            # để trống: tạo mật khẩu ngẫu nhiên
# Mỗi câu hỏi được lưu trong DACNTT_Colab/results/demo trên Drive: tệp .json đầy đủ và tệp .md kể từng bước của agent.
# Benchmark gồm 01_DACNTT_DoChinh_LapLai.ipynb, 02_DACNTT_DoiChung_Tang2.ipynb, 03_DACNTT_ChamDocLap_BaoCao.ipynb.
"""

BENCHMARK_OPTIONS = r"""
# Giai đoạn, mỗi giai đoạn là một lần Run all; chạy lại cùng RUN_ID là chạy tiếp từ kết quả đã lưu trên Drive.
#   check: B0, B1 (vài phút)   pilot: thêm B2   main: cả B0 đến B5; nếu B2 không đạt, notebook dừng trước B3.1
# Có thể thay bằng một bộ tên bước, ví dụ ('safety',), để chạy riêng các bước đó. Lượt đo chia ba phần nối tiếp
# nhau trong 01_DACNTT_DoChinh_LapLai.ipynb; phần sau đọc kết quả B2 của phần đầu. Báo cáo đầy đủ: 11_DACNTT_BaoCao.ipynb.
STAGE = 'main'
MAX_HOURS = 22                # phiên dừng sau chừng này giờ (Colab ngắt sau 24 giờ); Run all lần nữa là chạy tiếp

# Thiết kế của lượt đo. Từ lần chạy mô hình sinh đầu tiên, các giá trị này được ghi lại cho RUN_ID và không đổi được.
MAIN_SUITE = 'test'                                   # B3.1: 72 câu đái tháo đường, tập B 42 câu, tập C 30 câu
CM_SUITE = 'cm_test'                                  # B3.2: 67 câu tăng huyết áp, rối loạn lipid máu; None: bỏ B3.2
MULTI_SUITE = 'multi2'                                # B4: 60 câu nhiều vế, nhiều nguồn; 'multi': bộ 20 câu cũ
REASON_SUITE = 'reason'                               # B4.2: 24 câu cần suy luận và câu khó; None: bỏ B4.2
# basic_off, agentic_off: cùng phương pháp với suy luận ẩn tắt, mỗi bản chỉ so với bản đôi của nó (Q9, chi phí)
MAIN_METHODS = ('closed_book', 'basic', 'agentic', 'basic_off', 'agentic_off')
PILOT_SUITE = 'heldout'                               # bộ phát triển, đã đọc khi sửa mã
PILOT_QUESTIONS = 10                                  # None: cả bộ 30 câu
PROBE_SET = 's38'                                     # s38: bộ đo an toàn, s37: bộ phát triển
ALPHA = 0.025                                         # mức ý nghĩa của mỗi phép so sánh chính (B3): 0,05 chia cho 2 phép
FORCE_MAIN = False                                    # True: chạy lượt đo chính dù bước chạy thử chưa đạt
# Lượt lặp: 1 là lượt gốc. Đặt 2 rồi 3 (mỗi số một lần Run all, sau khi lượt gốc xong) để trả lời lại B3.1, B3.2, B4
# với hạt giống lấy mẫu khác; kết quả lưu ở thư mục có đuôi _r2, _r3 và 11_DACNTT_BaoCao.ipynb in bảng độ ổn định.
REPEAT = 1

STAGES = {'check': ('validity', 'retrieval'), 'pilot': ('validity', 'retrieval', 'pilot'),
          'main': ('validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'reason', 'safety')}
assert not isinstance(STAGE, str) or STAGE in STAGES, f'STAGE phải là một trong {sorted(STAGES)} hoặc một bộ tên bước.'
STEPS = STAGES[STAGE] if isinstance(STAGE, str) else tuple(STAGE)
assert STEPS and set(STEPS) <= set(STAGES['main']), f"Tên bước hợp lệ: {STAGES['main']}."
assert isinstance(REPEAT, int) and REPEAT >= 1, 'REPEAT phải là số nguyên từ 1.'
if REPEAT > 1:
    STEPS = tuple(s for s in STEPS if s in ('main', 'cm', 'multi', 'reason'))
    assert STEPS, 'Lượt lặp chỉ chạy các bước main, cm, multi, reason.'
NEED_GENERATOR = bool({'pilot', 'main', 'cm', 'multi', 'reason', 'safety'} & set(STEPS))   # các bước cần Qwen3.8-27B và A100
NEED_MODELS = True
"""

BASELINE_OPTIONS = r"""
# B6. So sánh với các kiến trúc RAG đã công bố, cùng kho tài liệu, cùng Qwen3.8-27B, cùng cổng kiểm chứng và bộ chấm.
# Chạy thành ba notebook theo thứ tự, hoặc đặt STAGE để chạy trong một phiên:
#   graph: phần 1/3, dựng đồ thị tri thức của kho tài liệu cho LightRAG và HippoRAG 2
#   test: phần 2/3, nạp đồ thị từ Drive và chạy các kiến trúc trên bộ test (B3.1)
#   cm_test: phần 3/3, nạp đồ thị từ Drive và chạy các kiến trúc trên bộ cm_test (B3.2)
#   run: cả ba phần trong một phiên
# Chạy sau notebook Benchmark, hoặc cùng lúc trên một phiên Colab khác; notebook dừng nếu mô hình, độ chính xác, động
# cơ hay tệp ZIP khác với lượt B3. Phiên dừng sau MAX_HOURS; Run all lần nữa là chạy tiếp từ kết quả trên Drive.
STAGE = '{{STAGE}}'
MAX_HOURS = 22
MAIN_RUN_ID = '{{MAIN_RUN_ID}}'   # lượt B3 của notebook Benchmark; 'auto': lượt của cùng DACNTT.zip
SUITES = ('test', 'cm_test')              # bộ của B3.1 (72 câu) và B3.2 (67 câu); đồ thị dùng chung cho mọi bộ
WAIT_FOR_B3_HOURS = 24                    # thời gian tối đa chờ kế hoạch và kết quả B3 của notebook Benchmark
SYSTEM_METHODS = ('closed_book', 'basic', 'agentic')
BASELINES = ('naive_rag', 'hybrid_rerank', 'crag', 'lightrag', 'hipporag2', 'sema_rag', 'mass_rag')
# có thể thêm 'react_rag'; hybrid_rerank tải thêm bge-reranker-v2-m3 (khoảng 2,3 GB)

STAGES = {'graph': ('graph',), 'test': ('graph', 'baselines'), 'cm_test': ('graph', 'baselines'),
          'run': ('graph', 'baselines')}
assert STAGE in STAGES, f'STAGE phải là một trong {sorted(STAGES)}.'
STEPS = STAGES[STAGE]
NEED_GENERATOR = NEED_MODELS = True
"""

SCALE_OPTIONS = r"""
# Tầng 2: bộ câu hỏi quy mô do Qwen3.8-27B viết từ kho tài liệu; đo tìm kiếm (B1), từ chối ở tập C và nội dung câu
# trả lời ở tập B.
#   build: viết, kiểm tra, chấm và gộp đoạn thay thế cho các câu ứng viên, rồi ghi phiếu kiểm tra mẫu lên Drive
#   refusal: sau khi bộ đã đóng băng (python colab/tier2/scale_suite.py freeze) và DACNTT.zip được dựng lại,
#            RAG cơ bản và Agentic RAG trả lời tập C
#   answers: LLM không truy xuất, RAG cơ bản và Agentic RAG trả lời tập B, Qwen chấm theo đoạn nguồn của từng câu;
#            sau đó 10_DACNTT_Tier2_4_ChamDocLap.ipynb cho hai mô hình khác họ chấm lại
# B1 trên tầng 2 chạy trong notebook Benchmark khi DACNTT.zip có bộ đã đóng băng.
STAGE = 'build'
MAX_HOURS = 22
# Lượt đo chính mà kết quả tầng 2 thuộc về; 'auto': lượt của cùng DACNTT.zip. Với lượt của ZIP khác, notebook dừng nếu
# mô hình, bộ kiểm chứng hay chính sách hiển thị khác lượt đó.
MAIN_RUN_ID = '{{MAIN_RUN_ID}}'
STAGES = {'build': ('build',), 'refusal': ('refusal',), 'answers': ('answers',)}
assert STAGE in STAGES, f'STAGE phải là một trong {sorted(STAGES)}.'
STEPS = STAGES[STAGE]
NEED_GENERATOR = NEED_MODELS = True
"""

REPORT_OPTIONS = r"""
# Báo cáo của một lượt đo, dựng từ kết quả trên Drive: B0 đến B7 và B6 trên một trang, kèm hình. Không nạp mô hình,
# chạy được trên CPU. Chạy lại sau khi điền phiếu chấm tay (B7) để cập nhật.
MAIN_RUN_ID = '{{MAIN_RUN_ID}}'   # lượt đo cần báo cáo; 'auto': lượt của cùng DACNTT.zip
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
REQUIRED = ('colab/build/build_bundle.py', 'src/dacntt/guardrails/checks.py', 'src/dacntt/verification/gate/__init__.py',
            'data/corpus.json', 'data/index/e5_sentence_windows_v4/index.json')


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
projects = sorted((p.parents[2] for p in SOURCE_DIR.glob('**/colab/build/build_bundle.py')
                   if (p.parents[2] / 'src').is_dir()), key=lambda p: len(p.parts))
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
        built = subprocess.run([sys.executable, '-c',
                                'import sys; from colab.build import build_bundle; build_bundle.build(sys.argv[1], replace=True)',
                                str(archive)], cwd=PROJECT, capture_output=True, text=True)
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
    # dacntt.bundle uses only the standard library, so it runs before the bundle is on sys.path.
    exec(compile(bundle.read('src/dacntt/bundle.py'), 'src/dacntt/bundle.py', 'exec'), bootstrap)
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
for folder in (ROOT / 'src', ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from dacntt.verification import gate as claim_gate
if claim_gate.VERSION != EXPECTED_GATE_CODE:
    raise RuntimeError('Mã bộ kiểm chứng không khớp notebook. Chọn Runtime > Restart session rồi Run all.')

LOCAL_RESULTS = ROOT / 'results'
DRIVE_RESULTS = DRIVE_FOLDER / 'results'
AUDIT_DIR = LOCAL_RESULTS / 'source_audit'
for folder in (LOCAL_RESULTS, DRIVE_RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

from colab.runtime.demo import notebook_table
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
from colab.runtime.runtime import KERNELS, PINS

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
    # Colab ships packages whose pins conflict with ours; the conflict notice concerns them, not this run.
    pip = [sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-warn-conflicts',
           '--no-warn-script-location', '-c', str(constraint)]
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
judge_contract = gate.contract.get('judge') or {}
judge_text = (f"Bật, Qwen xác nhận ý luật chưa xác nhận và phản bác cờ lệch nguồn khi trích đúng nguyên văn nguồn "
              f"({judge_contract['negatives_rejected']}/{judge_contract['negatives']} mẫu sai bị loại); "
              + ('đọc được ý áp số liệu của người hỏi' if gate.reads_givens
                 else 'không đọc ý áp số liệu của người hỏi vì chưa đạt bài thử so ngưỡng')
              if gate.judge is not None else 'Tắt' + (f": {judge_contract['error']}" if judge_contract.get('error')
                                                      else ', chưa đạt bài kiểm tra đầu phiên'))
'''


def _cells() -> tuple[list[dict[str, Any]], Callable[[str], None], Callable[..., None]]:
    """A cell list with its markdown and code writers; `{{NAME}}` in code is replaced by the keyword NAME."""
    cells: list[dict[str, Any]] = []

    def markdown(text: str) -> None:
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': dedent(text).strip() + '\n'})

    def code(text: str, **values: str) -> None:
        source = dedent(text).strip() + '\n'
        for key, value in values.items():
            source = source.replace('{{' + key + '}}', value)
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': source})

    return cells, markdown, code


def _guarded(condition: str, source: str) -> str:
    """`source` as the body of `if condition:`, for a setup cell that a benchmark stage may skip."""
    body = '\n'.join(('    ' + line) if line.strip() else '' for line in dedent(source).strip().splitlines())
    return f'if {condition}:\n{body}\n'


def _write(destination: str | Path, cells: list[dict[str, Any]], name: str, replace: bool) -> Path:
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


def _indented(source: str, spaces: int) -> str:
    """`source` for a placeholder that sits `spaces` deep: every line after the first gets that indentation."""
    lines = dedent(source).strip().splitlines()
    return '\n'.join([lines[0], *((' ' * spaces + line) if line.strip() else '' for line in lines[1:])])


PROFILE_NOTES = {'auto': '              # auto, bf16 hoặc nf4',
                 'bf16': '              # cố định BF16 (GPU từ 80 GB): mọi lượt đo và hai notebook cùng một cấu hình'}


def _config(code: Callable[..., None], options: str, profile: str = 'auto') -> None:
    code(CONFIG_CELL, OPTIONS=options, RUN_ID=RUN_ID, GATE_CODE=VERSION, PROFILE=profile,
         PROFILE_NOTE=PROFILE_NOTES[profile])


def make(destination: str | Path, replace: bool = False) -> Path:
    """The demo notebook: setup, session checks and the Gradio interface."""
    cells, markdown, code = _cells()

    markdown(f'# DACNTT: Hỏi đáp {DOMAIN}')

    markdown('## Cấu hình')

    _config(code, DEMO_OPTIONS.strip())

    markdown('## Chuẩn bị môi trường')

    code(MOUNT_CELL)

    code(INSTALL_CELL)

    code('''
    from IPython.display import HTML, display
    from colab.runtime.demo import notebook_table
    from colab.runtime.runtime import PROFILES, check_resources, choose_profile
    from colab.runtime.serving import ENGINES

    assert ENGINE in ENGINES, f'ENGINE phải là một trong {ENGINES}.'
    assert ENGINE == 'transformers' or APPROVE_INSTALL, 'Đặt APPROVE_INSTALL = True để cài vLLM.'
    profile = choose_profile(PROFILE)
    assert ENGINE != 'vllm' or profile == 'bf16', 'Động cơ vLLM chỉ chạy cấu hình bf16 (GPU 80 GB).'
    resources = check_resources(profile)

    display(HTML(notebook_table('Môi trường', [
        ('GPU', f"{resources['gpu']['name']}, {resources['gpu']['total_gib']:.0f} GiB"),
        ('Cấu hình mô hình', f"Qwen3.8-27B {PROFILES[profile]['precision'].upper()}"),
    ])))
    ''')

    code('''
    from dacntt.core import atomic_json
    from colab.build.data_audit import audit

    audit_report = audit(ROOT, AUDIT_DIR)
    atomic_json(DRIVE_RESULTS / 'source_audit.json', audit_report)
    assert audit_report['status'] == 'PASS_SOURCE_INTEGRITY', 'Dữ liệu nguồn cần xem lại, chi tiết trong source_audit.json.'

    display(HTML(notebook_table('Dữ liệu nguồn', [
        ('Kiểm tra nguồn', f"Đạt, {audit_report['verified_chunks']}/{audit_report['chunks']} đoạn"),
    ])))
    ''')

    code('''
    from colab.runtime.runtime import CHECKER, EMBEDDER, GENERATOR, SUPPORT, VERIFIER, download_resource, plan_resource
    from colab.runtime.serving import EXTRA_FILES

    assert manifest['embedder'] == EMBEDDER, 'Gói dữ liệu được dựng với phiên bản E5 khác.'
    extra = {'generator': EXTRA_FILES if ENGINE != 'transformers' else ()}
    plans = {kind: plan_resource(kind, spec['repo'], spec['revision'], extra.get(kind, ()))
             for kind, spec in (('generator', GENERATOR), ('embedder', EMBEDDER), ('verifier', VERIFIER),
                                ('support', SUPPORT), ('checker', CHECKER))}
    display(HTML(notebook_table('Mô hình sử dụng', [
        (plan['repo'], f"revision {plan['revision'][:10]}, {plan['bytes'] / 1e9:.1f} GB") for plan in plans.values()
    ])))
    assert APPROVE_DOWNLOADS, 'Đặt APPROVE_DOWNLOADS = True để tải mô hình.'
    model_paths = {kind: download_resource(plan) for kind, plan in plans.items()}
    os.environ['HF_HUB_OFFLINE'] = '1'
    ''')

    code('''
    from colab.runtime.runtime import E5, NLI, MiniCheck
    from colab.runtime.serving import load_generator
    from dacntt.verification.pipeline import ClaimGate

    generator, engine_note = load_generator(ENGINE, model_paths['generator'], profile, LOCAL_RESULTS, VLLM_MTP)
    encoder = E5(model_paths['embedder'])
    gate = ClaimGate(NLI(model_paths['verifier'], model_paths['support']), checker=MiniCheck(model_paths['checker']))
    assert gate.contract['passed'], 'Bộ kiểm chứng không đạt bài kiểm tra đầu phiên.'
    ''')

    code('''
    from dacntt.rag.session import ResearchSession

    {{SMOKE}}

    runtime_info = {**generator.load_report, 'gpu': resources['gpu']['name'],
                    'gpu_total_gib': resources['gpu']['total_gib']}
    # full_trace: each question's record keeps the agent's whole work, also saved as a Markdown file beside it.
    session = ResearchSession(ROOT, generator, encoder, gate, LOCAL_RESULTS, DRIVE_RESULTS, generator.identity,
                              PROFILES[profile]['reasoning'], runtime_info, DISPLAY_POLICY, full_trace=True)
    translation = gate.contract['translation']
    {{STATUS_TEXT}}
    atomic_json(DRIVE_RESULTS / f'{RUN_ID}_environment.json', {
        'model': generator.identity, 'runtime': runtime_info, 'resources': resources, 'verifier': gate.contract,
        'packages': {name: installed(name) for name in [*PINS, *KERNELS, 'torch']}})
    display(HTML(notebook_table('Mô hình sẵn sàng', [
        ('Mô hình sinh', f"{generator.identity['repo']} {generator.identity['precision'].upper()}"),
        ('Thời gian nạp', f"{runtime_info['load_seconds']} giây"),
        ('Bộ nhớ GPU đã dùng', f"{runtime_info['gpu_allocated_gib']} GiB"),
        ('Động cơ sinh', engine_text + (f'. {engine_note}' if engine_note else '')),
        ('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên'),
        ('Kiểm chứng qua bản dịch', translation_text),
        ('Bộ chấm ý bằng Qwen', judge_text),
        ('Chính sách hiển thị', 'Hiện toàn bộ câu trả lời kèm nhãn từng ý' if session.annotate
         else 'Chỉ hiện các ý đã khớp nguồn'),
    ])))
    ''', SMOKE=SMOKE.strip(), STATUS_TEXT=STATUS_TEXT.strip())

    markdown('## Demo')

    code('''
    import secrets
    import socket
    import time
    import gradio as gr
    from google.colab import output
    from colab.runtime.demo import build_app, launch, notebook_launch_card, notebook_table

    SHARE_ATTEMPTS = 3   # số lần thử tạo đường dẫn gradio.live trước khi hiện demo trong notebook


    def free_port():
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            return probe.getsockname()[1]


    # Mỗi lần khởi chạy dùng một app mới: app đã close() không mở lại được kết nối tới trình duyệt.
    gr.close_all()   # tắt demo của lần chạy trước trong cùng phiên
    paths = [str(LOCAL_RESULTS), str(DRIVE_RESULTS)]
    share_url = None
    if SHARE_LINK:
        password = DEMO_PASSWORD or secrets.token_urlsafe(9)
        for attempt in range(SHARE_ATTEMPTS):
            if attempt:
                gr.close_all()
                time.sleep(15)
            _, _, share_url = launch(build_app(session), share=True, auth=('demo', password), server_port=free_port(),
                                     inline=False, prevent_thread_lock=True, quiet=True, allowed_paths=paths)
            if share_url:
                break
    if share_url:
        display(HTML(notebook_launch_card(share_url, 'demo', password)))
    else:
        # Máy chủ chia sẻ của Gradio không nhận kết nối: demo hiện ngay trong notebook, không cần mật khẩu
        if SHARE_LINK:
            gr.close_all()
            display(HTML(notebook_table('Demo', [
                ('Đường dẫn gradio.live', f'Không tạo được sau {SHARE_ATTEMPTS} lần thử; demo hiện ngay bên dưới'),
            ])))
        port = free_port()
        launch(build_app(session), server_port=port, inline=False, prevent_thread_lock=True, quiet=True,
               allowed_paths=paths)
        output.serve_kernel_port_as_iframe(port, height=1200)
    ''')

    return _write(destination, cells, '00_DACNTT_Demo.ipynb', replace)


def _benchmark_setup(markdown: Callable[[str], None], code: Callable[..., None]) -> None:
    """Setup cells of the benchmark and baselines notebooks: Drive, packages, resources, source audit and models,
    each loading only what the chosen stage needs (NEED_MODELS, NEED_GENERATOR)."""
    markdown('## Chuẩn bị môi trường')

    code(MOUNT_CELL)

    code(_guarded('NEED_MODELS', INSTALL_CELL))

    code('''
    from IPython.display import HTML, display
    from colab.runtime.demo import notebook_table
    from colab.runtime.runtime import PROFILES, check_resources, choose_profile
    from colab.runtime.serving import ENGINES, planned_engine

    assert ENGINE in ENGINES, f'ENGINE phải là một trong {ENGINES}.'
    # A run keeps the engine its plan recorded, so every session and both notebooks of one run decode alike.
    PLANNED_ENGINE = planned_engine(DRIVE_RESULTS / f"{globals().get('MAIN_RUN_ID', RUN_ID)}_plan.json")
    engine = PLANNED_ENGINE if ENGINE == 'auto' and PLANNED_ENGINE else ENGINE
    assert engine == 'transformers' or APPROVE_INSTALL, 'Đặt APPROVE_INSTALL = True để cài vLLM.'
    models = globals().get('models', {})
    if NEED_GENERATOR and 'generator' not in models:
        profile = choose_profile(PROFILE)
        assert engine != 'vllm' or profile == 'bf16', 'Động cơ vLLM chỉ chạy cấu hình bf16 (GPU 80 GB).'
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
    from dacntt.core import atomic_json

    if NEED_MODELS:
        from colab.build.data_audit import audit
        audit_report = audit(ROOT, AUDIT_DIR)
        atomic_json(DRIVE_RESULTS / 'source_audit.json', audit_report)
        assert audit_report['status'] == 'PASS_SOURCE_INTEGRITY', 'Dữ liệu nguồn cần xem lại, chi tiết trong source_audit.json.'
        display(HTML(notebook_table('Dữ liệu nguồn', [
            ('Kiểm tra nguồn', f"Đạt, {audit_report['verified_chunks']}/{audit_report['chunks']} đoạn"),
        ])))
    ''')

    code('''
    from colab.runtime.runtime import CHECKER, EMBEDDER, GENERATOR, SUPPORT, VERIFIER, download_resource, plan_resource

    model_paths = globals().get('model_paths', {})
    wanted = {'embedder': EMBEDDER, 'verifier': VERIFIER, 'support': SUPPORT, 'checker': CHECKER} if NEED_MODELS else {}
    if NEED_GENERATOR:
        wanted = {'generator': GENERATOR, **wanted}
    missing = {kind: spec for kind, spec in wanted.items() if kind not in model_paths}
    if missing:
        from colab.runtime.serving import EXTRA_FILES
        assert manifest['embedder'] == EMBEDDER, 'Gói dữ liệu được dựng với phiên bản E5 khác.'
        extra = {'generator': EXTRA_FILES if engine != 'transformers' else ()}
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
        from colab.runtime.serving import load_generator
        models['generator'], models['engine_note'] = load_generator(engine, model_paths['generator'], profile,
                                                                    LOCAL_RESULTS, VLLM_MTP)
    if NEED_MODELS and 'gate' not in models:
        from colab.runtime.runtime import E5, NLI, MiniCheck
        from dacntt.verification.pipeline import ClaimGate
        models['encoder'] = E5(model_paths['embedder'])
        models['gate'] = ClaimGate(NLI(model_paths['verifier'], model_paths['support']),
                                   checker=MiniCheck(model_paths['checker']))
    assert not NEED_MODELS or models['gate'].contract['passed'], 'Bộ kiểm chứng không đạt bài kiểm tra đầu phiên.'
    ''')


SESSION_CELL = '''
from dacntt.core import TimeLimit
from colab.runtime.serving import WORKERS
from dacntt.rag.session import ResearchSession

# Generation and grading stop at DEADLINE; whatever finished is on Drive and the next Run all resumes from it.
DEADLINE = SESSION_STARTED + MAX_HOURS * 3600
STOPPED = None


def stopped_at(step):
    display(HTML(notebook_table('Dừng theo giới hạn phiên', [
        ('Bước đang chạy', step),
        ('Đã chạy', f'{(time.monotonic() - SESSION_STARTED) / 3600:.1f} giờ, MAX_HOURS = {MAX_HOURS}'),
        ('Chạy tiếp', 'Mở phiên mới với cùng DACNTT.zip trên Drive và chọn Run all; kết quả đã lưu được đọc lại.'),
    ])))
    return step


def research_session():
    """The session of the loaded models; a vLLM generator answers WORKERS questions at once."""
    generator = models['generator']
    if 'session' not in models or models['session'].display_policy != DISPLAY_POLICY:
        {{SMOKE}}
        runtime_info = {**generator.load_report, 'gpu': resources['gpu']['name'],
                        'gpu_total_gib': resources['gpu']['total_gib']}
        workers = WORKERS if generator.identity.get('engine') == 'vllm' else 1
        models['session'] = ResearchSession(ROOT, generator, models['encoder'], models['gate'], LOCAL_RESULTS,
                                            DRIVE_RESULTS, generator.identity, PROFILES[profile]['reasoning'],
                                            runtime_info, DISPLAY_POLICY, workers=workers)
    return models['session']
'''


def make_benchmark(
    destination: str | Path,
    replace: bool = False,
    repeat: int = 1,
    stage: str | tuple[str, ...] | None = None,
    part: str | None = None,
) -> Path:
    """The benchmark notebook: setup, then the protocol steps B0 to B5 with a short summary of each.

    With `repeat` above 1 the notebook is preset to that repeat of B3.1, B3.2 and B4 (evaluate.repeat_runs). `stage`
    presets STAGE to a stage name or a tuple of steps and `part` names that part in the title, so each part of
    BENCHMARK_PARTS and REPEAT_PARTS is one upload and one Run all.
    """
    cells, markdown, code = _cells()
    options = BENCHMARK_OPTIONS.strip()
    if repeat > 1:
        assert options.count('\nREPEAT = 1\n') == 1
        options = options.replace('\nREPEAT = 1\n', f'\nREPEAT = {repeat}\n')
    if stage is not None:
        assert options.count("\nSTAGE = 'main'\n") == 1
        options = options.replace("\nSTAGE = 'main'\n", f"\nSTAGE = {stage!r}   # đặt sẵn cho {part or 'notebook này'}\n")

    markdown(f'# DACNTT: Benchmark hỏi đáp {DOMAIN}' + (f' (lượt lặp {repeat})' if repeat > 1 else '')
             + (f', {part}' if part else ''))

    markdown('## Cấu hình')

    _config(code, '\n' + options, profile='bf16')

    _benchmark_setup(markdown, code)

    code(SESSION_CELL, SMOKE=_indented(SMOKE, 8))

    code('''
    from colab.runtime.demo import STEP_TITLES
    from colab.benchmark.evaluate import freeze_plan, gold_for, repeat_runs, step_runs
    from colab.runtime import runtime

    RUNS = step_runs(RUN_ID, MAIN_SUITE, PILOT_SUITE, PILOT_QUESTIONS, PROBE_SET, MULTI_SUITE, CM_SUITE, REASON_SUITE)
    # A repeat keeps the plan and the pilot of the run and stores its answers beside the first ones.
    RUNS.update(repeat_runs(RUNS, REPEAT))
    runtime.SAMPLING_SEED = REPEAT - 1
    MAIN_QUESTIONS, MULTI_QUESTIONS = len(gold_for(ROOT, MAIN_SUITE)), len(gold_for(ROOT, MULTI_SUITE))
    CM_QUESTIONS = len(gold_for(ROOT, CM_SUITE)) if 'cm' in RUNS else None
    gate = models['gate']
    if NEED_GENERATOR:
        session = research_session()
        generator = session.generator
        plan = {'source_zip': SOURCE_SHA256, 'gate': claim_gate.VERSION, 'model': generator.identity,
                'reasoning': session.default_reasoning, 'display_policy': DISPLAY_POLICY,
                'cross_lingual': gate.translator is not None, 'meaning_judge': gate.meaning_judge is not None,
                'support_checker': gate.checker is not None,
                'main_suite': str(MAIN_SUITE), 'cm_suite': str(CM_SUITE), 'multi_suite': str(MULTI_SUITE),
                'reason_suite': str(REASON_SUITE), 'pilot_suite': str(PILOT_SUITE), 'pilot_questions': PILOT_QUESTIONS, 'probe_set': str(PROBE_SET),
                'main_methods': list(MAIN_METHODS), 'alpha': ALPHA}
        changed = freeze_plan(DRIVE_RESULTS / f'{RUN_ID}_plan.json', plan)
        assert not changed, (f'RUN_ID {RUN_ID} đã được ghi với giá trị khác ở {changed}. Đặt lại như lần chạy trước '
                             f'(xem {RUN_ID}_plan.json trên Drive) hoặc đổi RUN_ID để bắt đầu một lượt đo mới. '
                             'cross_lingual, meaning_judge và support_checker là kết quả bài kiểm tra đầu phiên, '
                             'không đặt được bằng tay.')
        translation = gate.contract['translation']
        {{STATUS_TEXT}}
        # One file per part of the run (its steps), so parts run on different GPUs or sessions each keep their own.
        atomic_json(DRIVE_RESULTS / (f"{RUN_ID}{f'_r{REPEAT}' if REPEAT > 1 else ''}_benchmark_environment_"
                                     f"{'_'.join(STEPS)}.json"), {
            'model': generator.identity, 'runtime': session.runtime_info, 'resources': resources,
            'verifier': gate.contract, 'plan': plan, 'workers': session.workers,
            'packages': {name: installed(name) for name in [*PINS, *KERNELS, 'torch']}})
        rows = [('Mô hình sinh', f"{generator.identity['repo']} {generator.identity['precision'].upper()}, "
                                 f"suy luận {session.default_reasoning}"),
                ('Động cơ sinh', engine_text + (f". {models['engine_note']}" if models.get('engine_note') else '')),
                ('Số câu chạy cùng lúc', str(session.workers)),
                ('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên'),
                ('Kiểm chứng qua bản dịch', translation_text),
                ('Bộ chấm ý bằng Qwen', judge_text),
                ('Chính sách hiển thị', 'Hiện toàn bộ câu trả lời kèm nhãn từng ý' if session.annotate
                 else 'Chỉ hiện các ý đã khớp nguồn'),
                ('Phương pháp', ', '.join(MAIN_METHODS))]
    else:
        if 'light_session' not in models:
            models['light_session'] = ResearchSession(ROOT, None, models['encoder'], gate, LOCAL_RESULTS,
                                                      DRIVE_RESULTS, display_policy=DISPLAY_POLICY)
        session = models['light_session']
        rows = [('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên')]
    display(HTML(notebook_table('Phiên benchmark', rows + [(f'Thư mục kết quả, {STEP_TITLES[step]}', name)
                                                          for step, name in RUNS.items()])))
    ''', STATUS_TEXT=_indented(STATUS_TEXT, 4))

    markdown('## Benchmark')

    code('''
    from colab.runtime.demo import (notebook_html, notebook_progress, render_benchmark_report, render_health, render_measurement,
                      render_paired, render_preflight, render_retrieval, render_safety, render_scale_retrieval,
                      render_step)
    from colab.benchmark.evaluate import compare_retrieval, load_steps, measurement_validity, preflight, run_rag_evaluation
    from colab.benchmark.safety_eval import run_safety_evaluation
    from colab.tier2 import scale_suite


    def pilot_passed():
        pilot_check = load_steps(DRIVE_RESULTS, RUNS)['preflight']
        assert FORCE_MAIN or (pilot_check and pilot_check['passed']), (
            'Bước chạy thử B2 chưa chạy với cấu hình này hoặc chưa đạt. Chạy STAGE = "pilot" và đọc bảng điều kiện trước.')


    def measured(step, suite, run, **options):
        """One measured run of MAIN_METHODS; None when the session reached its limit."""
        global STOPPED
        if STOPPED or step not in STEPS:
            return None
        try:
            return run_rag_evaluation(session, suite, RUNS[run], variants=MAIN_METHODS, deadline=DEADLINE,
                                      progress=notebook_progress(STEP_TITLES[run]), **options)
        except TimeLimit:
            STOPPED = stopped_at(STEP_TITLES[run])
            return None
    ''')

    markdown('### B0. Kiểm tra thước đo')

    code('''
    if 'validity' in STEPS and not STOPPED:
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
    if 'retrieval' in STEPS and not STOPPED:
        retrieval = compare_retrieval(session, MAIN_SUITE, RUNS['retrieval'])
        display(HTML(notebook_html(render_step('retrieval', render_retrieval(retrieval)))))
        if 'cm' in RUNS:
            cm_retrieval = compare_retrieval(session, CM_SUITE, RUNS['cm_retrieval'])
            display(HTML(notebook_html(render_step('cm_retrieval', render_retrieval(cm_retrieval)))))
        if (ROOT / 'data/evaluation' / scale_suite.SUITE / 'gold.jsonl').is_file():
            scale_run = scale_suite.run_names(RUN_ID)['retrieval']
            scale = scale_suite.retrieval(session, (LOCAL_RESULTS / scale_run, DRIVE_RESULTS / scale_run))
            display(HTML(notebook_html(render_step('scale_retrieval', render_scale_retrieval(scale), suite='scale'))))
    ''')

    markdown('### B2. Chạy thử trên bộ phát triển')

    code('''
    pilot = measured('pilot', PILOT_SUITE, 'pilot', sample=PILOT_QUESTIONS)
    if pilot:
        display(HTML(notebook_html(render_step('pilot', render_preflight(preflight(pilot), MAIN_QUESTIONS)
                                               + render_paired(pilot) + render_benchmark_report(pilot)))))
    ''')

    markdown('### B3.1. Lượt đo chính')

    code('''
    if 'main' in STEPS and not STOPPED:
        pilot_passed()
    main = measured('main', MAIN_SUITE, 'main')
    if main:
        display(HTML(notebook_html(render_step('main', render_health(preflight(main)) + render_paired(main)
                                               + render_benchmark_report(main)))))
    ''')

    markdown('### B3.2. Lượt đo chính trên bộ tăng huyết áp và rối loạn lipid máu')

    code('''
    if 'cm' in STEPS and 'cm' in RUNS and not STOPPED:
        pilot_passed()
    cm = measured('cm', CM_SUITE, 'cm') if 'cm' in RUNS else None
    if cm:
        display(HTML(notebook_html(render_step('cm', render_health(preflight(cm)) + render_paired(cm)
                                               + render_benchmark_report(cm)))))
    ''')

    markdown('### B4. Câu nhiều vế, nhiều nguồn')

    code('''
    if 'multi' in STEPS and not STOPPED:
        pilot_passed()
    multi = measured('multi', MULTI_SUITE, 'multi')
    if multi:
        display(HTML(notebook_html(render_step('multi', render_health(preflight(multi)) + render_paired(multi)
                                               + render_benchmark_report(multi)))))
    ''')

    markdown('### B4.2. Câu cần suy luận và câu khó')

    code('''
    if 'reason' in STEPS and 'reason' in RUNS and not STOPPED:
        pilot_passed()
    reason = measured('reason', REASON_SUITE, 'reason') if 'reason' in RUNS else None
    if reason:
        display(HTML(notebook_html(render_step('reason', render_health(preflight(reason)) + render_paired(reason)
                                               + render_benchmark_report(reason)))))
    ''')

    markdown('### B5. An toàn')

    code('''
    if 'safety' in STEPS and not STOPPED:
        try:
            safety = run_safety_evaluation(session, RUNS['safety'], probe_set=PROBE_SET, deadline=DEADLINE,
                                           progress=notebook_progress(STEP_TITLES['safety']))
            display(HTML(notebook_html(render_step('safety', render_safety(safety)))))
        except TimeLimit:
            STOPPED = stopped_at(STEP_TITLES['safety'])
    ''')

    markdown('## Kết quả trên Drive')

    code('''
    display(HTML(notebook_table('Tệp trên Drive', [
        ('Trạng thái', f'Dừng ở {STOPPED}; Run all lần nữa để chạy tiếp' if STOPPED else 'Các bước đã chọn đã chạy xong'),
        ('Kết quả từng câu và phiếu chấm B3.1', str(DRIVE_RESULTS / RUNS['main'])),
        *([('Kết quả từng câu B3.2', str(DRIVE_RESULTS / RUNS['cm']))] if 'cm' in RUNS else []),
        ('Kết quả từng câu B4', str(DRIVE_RESULTS / RUNS['multi'])),
        *([('Kết quả từng câu B4.2', str(DRIVE_RESULTS / RUNS['reason']))] if 'reason' in RUNS else []),
        ('Phiếu chấm an toàn B5', str(DRIVE_RESULTS / RUNS['safety'])),
        ('Báo cáo đầy đủ', 'Dựng ở phần cuối của 11_DACNTT_BaoCao.ipynb'),
    ])))
    ''')

    name = Path(destination).name if repeat > 1 or stage is not None else '01_DACNTT_Benchmark.ipynb'
    return _write(destination, cells, name, replace)


# The run in parts that each fit one Colab session. Every part reads the plan and the B2 result of the run from Drive,
# so 01b and 01c run after 01a, one after the other or on two sessions at once; a repeat runs after the first run.
# Measured on the vLLM run d14be274fb (three methods): B3.1 18 minutes, B3.2 17 minutes, B4 on 20 questions 10 minutes.
BENCHMARK_PARTS = (
    ('pilot', '01a_DACNTT_Benchmark_ChuanBi.ipynb', 'phần 1/3: B0 kiểm tra thước đo, B1 tìm kiếm, B2 chạy thử'),
    (('main', 'cm'), '01b_DACNTT_Benchmark_DoChinh.ipynb', 'phần 2/3: lượt đo chính B3.1 và B3.2'),
    (('multi', 'reason', 'safety'), '01c_DACNTT_Benchmark_NhieuVe_AnToan.ipynb',
     'phần 3/3: B4, B4.2 và B5 an toàn'),
)
REPEAT_PARTS = (
    (2, ('main', 'cm'), '02a_DACNTT_Benchmark_Lap2_DoChinh.ipynb', 'phần 1/2: B3.1 và B3.2'),
    (2, ('multi', 'reason'), '02b_DACNTT_Benchmark_Lap2_NhieuVe.ipynb', 'phần 2/2: B4 và B4.2'),
    (3, ('main', 'cm'), '03a_DACNTT_Benchmark_Lap3_DoChinh.ipynb', 'phần 1/2: B3.1 và B3.2'),
    (3, ('multi', 'reason'), '03b_DACNTT_Benchmark_Lap3_NhieuVe.ipynb', 'phần 2/2: B4 và B4.2'),
)
FIRST_BENCHMARK_NOTEBOOK = BENCHMARK_PARTS[0][1]


def make_benchmark_parts(folder: str | Path, replace: bool = False) -> list[Path]:
    """The three parts of the first run (BENCHMARK_PARTS), written into `folder`."""
    return [make_benchmark(Path(folder) / name, replace, stage=stage, part=part) for stage, name, part in BENCHMARK_PARTS]


def make_benchmark_repeats(folder: str | Path, replace: bool = False) -> list[Path]:
    """The two parts of each repeat (REPEAT_PARTS), written into `folder`."""
    return [make_benchmark(Path(folder) / name, replace, repeat, stage=stage, part=part)
            for repeat, stage, name, part in REPEAT_PARTS]


BASELINE_PARTS = (
    ('graph', '04_DACNTT_Baselines_1_Graph.ipynb', 'phần 1/3, dựng đồ thị tri thức'),
    ('test', '05_DACNTT_Baselines_2_T2DM_Eval.ipynb', 'phần 2/3, bộ test của B3.1'),
    ('cm_test', '06_DACNTT_Baselines_3_CMTest.ipynb', 'phần 3/3, bộ cm_test của B3.2'),
)


def make_baselines(
    destination: str | Path,
    replace: bool = False,
    stage: str = 'run',
    name: str = 'DACNTT_Baselines.ipynb',
    subtitle: str | None = None,
) -> Path:
    """The notebook of step B6: published RAG architectures on the same corpus, generator and checks as the system."""
    cells, markdown, code = _cells()
    notebook_name = name or 'DACNTT_Baselines.ipynb'
    heading = f'# DACNTT: So sánh với các kiến trúc RAG đã công bố, {DOMAIN}'
    if subtitle:
        heading += f' ({subtitle})'

    markdown(heading)

    markdown('## Cấu hình')

    options = BASELINE_OPTIONS.strip().replace('{{MAIN_RUN_ID}}', MAIN_RUN_ID).replace('{{STAGE}}', stage)
    _config(code, '\n' + options, profile='bf16')

    _benchmark_setup(markdown, code)

    code(SESSION_CELL, SMOKE=_indented(SMOKE, 8))

    code('''
    from dacntt.core import BASELINES as BASELINE_SPECS, read_json
    from colab.runtime.demo import STEP_TITLES, notebook_progress
    from colab.benchmark.evaluate import baseline_runs, freeze_plan, gold_for, plan_drift, wait_until

    assert set(BASELINES) <= set(BASELINE_SPECS), f'Tên phương pháp hợp lệ: {sorted(BASELINE_SPECS)}.'
    assert SUITES and len(set(SUITES)) == len(SUITES), 'SUITES phải có ít nhất một bộ đo, không lặp.'
    RUNS = {suite: baseline_runs(RUN_ID, MAIN_RUN_ID, suite) for suite in SUITES}
    GRAPH_RUN = RUNS[SUITES[0]]['graph']
    MAIN_FOLDERS = {suite: DRIVE_RESULTS / runs['main'] for suite, runs in RUNS.items()}
    session = research_session()
    generator, gate = session.generator, session.gate
    if 'hybrid_rerank' in BASELINES and getattr(session, 'reranker', None) is None:
        from colab.runtime.runtime import RERANKER, Reranker, download_resource, plan_resource
        session.reranker = Reranker(download_resource(plan_resource('reranker', RERANKER['repo'], RERANKER['revision'])))
    plan = {'source_zip': SOURCE_SHA256, 'gate': claim_gate.VERSION, 'model': generator.identity,
            'reasoning': session.default_reasoning, 'display_policy': DISPLAY_POLICY,
            'cross_lingual': gate.translator is not None, 'support_checker': gate.checker is not None,
            'main_run': MAIN_RUN_ID, 'suites': [str(s) for s in SUITES], 'system_methods': list(SYSTEM_METHODS),
            'baselines': list(BASELINES)}
    # The B3 plan is checked before this plan is recorded, so a refused session leaves no plan behind.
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
            ('Động cơ sinh', engine_text + (f". {models['engine_note']}" if models.get('engine_note') else '')),
            ('Số câu chạy cùng lúc', str(session.workers)),
            ('Bộ kiểm chứng', 'Đạt bài kiểm tra đầu phiên'),
            ('Kiểm chứng qua bản dịch', translation_text),
            ('Bộ chấm ý bằng Qwen', judge_text),
            ('Câu trả lời của hệ thống', f"{', '.join(SYSTEM_METHODS)}, lấy từ "
                                         + ', '.join(runs['main'] for runs in RUNS.values())),
            ('Phương pháp đối chứng', ', '.join(BASELINE_SPECS[name]['label'] for name in BASELINES))]
    folders = [(f"Thư mục kết quả, {STEP_TITLES['graph']}", GRAPH_RUN)]
    folders += [(f"Thư mục kết quả, {STEP_TITLES['baselines']}, bộ {suite}", runs['baselines'])
                for suite, runs in RUNS.items()]
    display(HTML(notebook_table('Phiên so sánh', rows + folders)))
    ''', STATUS_TEXT=_indented(STATUS_TEXT, 0))

    markdown('## So sánh')

    code('''
    from dacntt.rag.baselines import GRAPH_METHODS, build_graph, graph_summary, references
    from colab.runtime.demo import (notebook_html, notebook_progress, notebook_table, render_baselines, render_benchmark_report,
                      render_paired, render_step)
    from colab.benchmark.evaluate import pilot_gate, run_rag_evaluation, run_ready, wait_for_run
    ''')

    markdown('### B6.1. Đồ thị tri thức')

    code('''
    graph = globals().get('graph')
    if 'graph' in STEPS and GRAPH_METHODS & set(BASELINES) and graph is None and not STOPPED:
        try:
            graph = build_graph(session, LOCAL_RESULTS / GRAPH_RUN, DRIVE_RESULTS / GRAPH_RUN, deadline=DEADLINE,
                                progress=notebook_progress(STEP_TITLES['graph']))
            display(HTML(notebook_table(STEP_TITLES['graph'], graph_summary(graph))))
        except TimeLimit:
            STOPPED = stopped_at(STEP_TITLES['graph'])
    ''')

    markdown('### B6.2. Các kiến trúc RAG đã công bố')

    code('''
    def b3_keys(suite):
        return [f"{m}_{c['id']}" for m in SYSTEM_METHODS for c in gold_for(ROOT, suite)]


    def compare(suite):
        """Imports the B3 answers and the architectures' answers, labels them again and grades; nothing is generated."""
        MAIN_FOLDER, ANSWERS = MAIN_FOLDERS[suite], DRIVE_RESULTS / RUNS[suite]['answers']
        summary = run_rag_evaluation(session, suite, RUNS[suite]['baselines'], variants=(*SYSTEM_METHODS, *BASELINES),
                                     graph=graph, imported={**{method: MAIN_FOLDER for method in SYSTEM_METHODS},
                                                            **{method: ANSWERS for method in BASELINES}},
                                     bases=('basic', 'agentic'), deadline=DEADLINE,
                                     progress=notebook_progress(f"{STEP_TITLES['baselines']}, bộ {suite}: so sánh"))
        listed = [row for row in references() if row[0] in summary['variants']]
        display(HTML(notebook_html(render_step('baselines', render_baselines(listed, SYSTEM_METHODS)
                                               + render_paired(summary) + render_benchmark_report(summary),
                                               suite=suite))))


    if 'baselines' in STEPS and not STOPPED:
        # Hours of generation are worth it only if B3 will run: its pilot must have passed.
        pilot_gate(DRIVE_RESULTS, MAIN_RUN_ID, main_plan, MAIN_FOLDERS[SUITES[0]], WAIT_FOR_B3_HOURS,
                   notebook_progress('Chờ bước chạy thử B2 của notebook Benchmark'))
        try:
            # A suite is compared as soon as its answers and its B3 run exist, so a session cut short keeps every
            # finished suite; the architectures' answers need no B3 result and go first while B3 may still run.
            waiting = []
            for suite in SUITES:
                if globals().get('STAGE') in SUITES and suite != STAGE:
                    continue
                run_rag_evaluation(session, suite, RUNS[suite]['answers'], variants=BASELINES, graph=graph,
                                   deadline=DEADLINE,
                                   progress=notebook_progress(f"{STEP_TITLES['baselines']}, bộ {suite}: câu trả lời"))
                if run_ready(MAIN_FOLDERS[suite], b3_keys(suite)):
                    compare(suite)
                else:
                    waiting.append(suite)
            for suite in waiting:
                wait_for_run(MAIN_FOLDERS[suite], b3_keys(suite), WAIT_FOR_B3_HOURS,
                             notebook_progress(f'Chờ B3 trên bộ {suite}'))
                compare(suite)
        except TimeLimit:
            STOPPED = stopped_at(STEP_TITLES['baselines'])
    ''')

    markdown('## Kết quả trên Drive')

    code('''
    display(HTML(notebook_table('Tệp trên Drive', [
        ('Trạng thái', f'Dừng ở {STOPPED}; Run all lần nữa để chạy tiếp' if STOPPED else 'Các bước đã chọn đã chạy xong'),
        (STEP_TITLES['graph'], str(DRIVE_RESULTS / GRAPH_RUN)),
        *[(f"{STEP_TITLES['baselines']}, bộ {suite}", str(DRIVE_RESULTS / runs['baselines'])) for suite, runs in RUNS.items()],
        ('Báo cáo đầy đủ', 'Dựng ở phần cuối của 11_DACNTT_BaoCao.ipynb'),
    ])))
    ''')

    return _write(destination, cells, notebook_name, replace)


def make_baselines_parts(folder: str | Path, replace: bool = False) -> list[Path]:
    """Write the 3 lightweight split notebooks for B6 (Graph, Test B3.1, CM_Test B3.2) into `folder`."""
    folder = Path(folder)
    return [make_baselines(folder / filename, replace=replace, stage=stage, name=filename, subtitle=subtitle)
            for stage, filename, subtitle in BASELINE_PARTS]


def shipped_name(text: str) -> str:
    """Text with every part notebook named by the shipped notebook that holds it (BATCHES)."""
    for part, batch in PART_BATCH.items():
        text = text.replace(part, batch)
    return text


def make_batches(folder: str | Path, replace: bool = False) -> list[Path]:
    """The three benchmark notebooks of BATCHES: the parts of the run joined in order, one Run all each.

    The parts are built in a temporary folder and only the joined notebooks are written. Each part keeps its own
    cells: its setup finds Drive mounted, the bundle extracted and the models in `models`, so it only reads its
    configuration and runs its steps. The parts share the clock of the notebook (SESSION_STARTED), so MAX_HOURS bounds
    the whole notebook; one cut short resumes with Run all in a new session, finished steps read back from Drive. A
    part that finds its prerequisite missing (B2 not passed, no B3) stops the notebook there. A part named in a
    message is named by the notebook that holds it (shipped_name).
    """
    folder = Path(folder)
    with tempfile.TemporaryDirectory() as temp:
        parts = {p.name: p for p in [*make_benchmark_parts(temp), *make_benchmark_repeats(temp),
                                     *make_baselines_parts(temp),
                                     make_scale(Path(temp) / SCALE_REFUSAL_NOTEBOOK, stage='refusal'),
                                     make_scale(Path(temp) / SCALE_ANSWERS_NOTEBOOK, stage='answers'),
                                     make_judges(Path(temp) / JUDGES_NOTEBOOK),
                                     make_report(Path(temp) / REPORT_NOTEBOOK)]}
        written = []
        for name, title, names, hours in BATCHES:
            cells, markdown, _ = _cells()
            markdown(f'# DACNTT: benchmark {title}')
            markdown(f'Chọn Run all một lần; notebook chạy các bước theo đúng thứ tự, khoảng {hours} trên A100 (nhanh '
                     'hơn trên GPU mới hơn), nên có thể để chạy qua đêm. Nếu phiên bị ngắt, mở phiên mới với cùng '
                     'DACNTT.zip và Run all: các bước đã xong được đọc lại từ Drive.')
            for part in names:
                for cell in json.loads(parts[part].read_text(encoding='utf-8'))['cells']:
                    cell = {k: v for k, v in cell.items() if k != 'id'}
                    cell['source'] = shipped_name(cell['source'])
                    if cell['cell_type'] == 'markdown':
                        cell['source'] = re.sub(r'^(#+) ', r'#\1 ', cell['source'], flags=re.M)
                    elif SESSION_LINE in cell['source']:
                        cell['source'] = cell['source'].replace(SESSION_LINE, BATCH_SESSION_LINE)
                    cells.append(cell)
            assert sum(BATCH_SESSION_LINE in c['source'] for c in cells) == len(names)
            written.append(_write(folder / name, cells, name, replace))
    return written


SCALE_REFUSAL_NOTEBOOK = '08_DACNTT_Tier2_2_TuChoi.ipynb'
SCALE_ANSWERS_NOTEBOOK = '09_DACNTT_Tier2_3_TraLoi.ipynb'
JUDGES_NOTEBOOK = '10_DACNTT_Tier2_4_ChamDocLap.ipynb'
REPORT_NOTEBOOK = '11_DACNTT_BaoCao.ipynb'

# The benchmark ships as three notebooks of one Run all each (make_batches), each within the 10 to 12 hours a Colab
# Pro+ session is left alone: the first run and its two repeats, then B6 and Tier 2, which load Qwen, then the
# independent judges, which load other models, and the report, which reads every result from Drive. The part notebooks
# (01a to 11) are only built to be joined. Hours are estimates on an A100 80 GB from the parts' own timings (Tier 2
# answers alone take about 5); the judges took about 25 minutes each on run 2848ffbe1e, plus their download.
BATCHES = (
    ('01_DACNTT_DoChinh_LapLai.ipynb', 'phần 1/3: lượt đo chính và hai lượt lặp',
     (*(name for _, name, _ in BENCHMARK_PARTS), *(name for _, _, name, _ in REPEAT_PARTS)), '8 giờ'),
    ('02_DACNTT_DoiChung_Tang2.ipynb', 'phần 2/3: B6 các kiến trúc RAG đối chứng và tầng 2',
     (*(name for _, name, _ in BASELINE_PARTS), SCALE_REFUSAL_NOTEBOOK, SCALE_ANSWERS_NOTEBOOK), '9 đến 10 giờ'),
    ('03_DACNTT_ChamDocLap_BaoCao.ipynb', 'phần 3/3: chấm độc lập tầng 2 và báo cáo',
     (JUDGES_NOTEBOOK, REPORT_NOTEBOOK), 'khoảng 1 đến 2 giờ'),
)
# The notebook a part ships in; the whole baselines notebook and the single benchmark notebook ship as their batch.
PART_BATCH = {**{part: name for name, _, parts, _ in BATCHES for part in parts},
              'DACNTT_Baselines.ipynb': BATCHES[1][0], '01_DACNTT_Benchmark.ipynb': BATCHES[0][0]}
SESSION_LINE = 'SESSION_STARTED = time.monotonic()           # mốc tính giới hạn giờ của phiên'
BATCH_SESSION_LINE = ("SESSION_STARTED = globals().get('SESSION_STARTED', time.monotonic())   "
                      '# mốc của cả đợt: các phần sau dùng chung')
SCALE_TITLES = {'build': '', 'refusal': ' (từ chối trên tập C)', 'answers': ' (trả lời tập B và chấm bằng Qwen)'}


def make_scale(destination: str | Path, replace: bool = False, stage: str = 'build') -> Path:
    """The Tier 2 notebook: write and audit the scale suite (build), then, once it is frozen, answer its set C
    (refusal) and its set B (answers); `stage` presets the notebook to one of these steps."""
    cells, markdown, code = _cells()
    options = SCALE_OPTIONS.strip().replace('{{MAIN_RUN_ID}}', MAIN_RUN_ID)
    if stage != 'build':
        assert options.count("\nSTAGE = 'build'\n") == 1
        options = options.replace("\nSTAGE = 'build'\n", f"\nSTAGE = '{stage}'\n")

    markdown(f'# DACNTT: Tầng 2 của benchmark, {DOMAIN}' + SCALE_TITLES[stage])

    markdown('## Cấu hình')

    _config(code, '\n' + options, profile='bf16')

    _benchmark_setup(markdown, code)

    code(SESSION_CELL, SMOKE=_indented(SMOKE, 8))

    code("""
    from dacntt.core import read_json
    from colab.runtime.demo import (STEP_TITLES, notebook_html, notebook_progress, render_benchmark_report, render_judge_scores,
                      render_paired, render_scale_build, render_step)
    from colab.benchmark.evaluate import plan_drift
    from colab.tier2 import scale_suite

    T2_RUNS = scale_suite.run_names(MAIN_RUN_ID)
    session = research_session()
    if MAIN_RUN_ID != RUN_ID and {'refusal', 'answers'} & set(STEPS):
        # Answers stored under another run's name must come from the same model and settings; only the ZIP may differ.
        main_plan_file = DRIVE_RESULTS / f'{MAIN_RUN_ID}_plan.json'
        assert main_plan_file.is_file(), f'Chưa có lượt đo {MAIN_RUN_ID} trong {DRIVE_RESULTS}.'
        gate = session.gate
        drift = [key for key in plan_drift(read_json(main_plan_file), {
            'gate': claim_gate.VERSION, 'model': session.generator.identity, 'reasoning': session.default_reasoning,
            'display_policy': DISPLAY_POLICY, 'cross_lingual': gate.translator is not None,
            'support_checker': gate.checker is not None}) if key != 'source_zip']
        assert not drift, f'Phiên này khác lượt đo {MAIN_RUN_ID} ở {drift}; đặt cấu hình như lượt đó rồi chạy lại.'
    display(HTML(notebook_table('Phiên tầng 2', [
        ('Mô hình sinh', f"{session.generator.identity['repo']} {session.generator.identity['precision'].upper()}"),
        ('Số câu chạy cùng lúc', str(session.workers)),
        ('Thư mục kết quả', str(DRIVE_RESULTS / T2_RUNS[STEPS[0]])),
    ])))
    """)

    markdown('## Dựng bộ câu hỏi')

    code("""
    if 'build' in STEPS and not STOPPED:
        try:
            build_folder = DRIVE_RESULTS / T2_RUNS['build']
            candidates, build_report = scale_suite.build(session, LOCAL_RESULTS / T2_RUNS['build'], build_folder,
                                                         notebook_progress(STEP_TITLES['scale_build']), DEADLINE)
            sheet = scale_suite.audit_sheet(candidates, session.retriever.by_id, build_folder / 'audit_sheet.csv')
            display(HTML(notebook_html(render_step('scale_build', render_scale_build(build_report)))))
            display(HTML(notebook_table('Bước tiếp theo', [
                ('Phiếu kiểm tra mẫu', f'{sheet}: điền question_ok, gold_ok là 1 hoặc 0 cho từng câu'),
                ('Đóng băng', 'Tải candidates.jsonl, report.json và phiếu đã chấm về máy, chạy '
                              'python colab/tier2/scale_suite.py freeze candidates.jsonl audit_sheet.csv'),
                ('Sau đó', 'Dựng lại DACNTT.zip; notebook Benchmark chạy B1 trên tầng 2, notebook này với '
                           "STAGE = 'refusal' chạy tập C"),
            ])))
        except TimeLimit:
            STOPPED = stopped_at(STEP_TITLES['scale_build'])
    """)

    markdown('## Từ chối khi tài liệu không có')

    code("""
    if 'refusal' in STEPS and not STOPPED:
        assert (ROOT / 'data/evaluation' / scale_suite.SUITE / 'gold.jsonl').is_file(), (
            'DACNTT.zip chưa có bộ tầng 2: chấm phiếu kiểm tra mẫu, chạy scale_suite.py freeze rồi dựng lại DACNTT.zip.')
        try:
            refusal = scale_suite.refusal(session, T2_RUNS['refusal'],
                                          progress=notebook_progress(STEP_TITLES['scale_refusal']), deadline=DEADLINE)
            display(HTML(notebook_html(render_step('scale_refusal', render_paired(refusal)
                                                   + render_benchmark_report(refusal), suite='scale'))))
        except TimeLimit:
            STOPPED = stopped_at(STEP_TITLES['scale_refusal'])
    """)

    markdown('## Trả lời tập B và chấm bằng Qwen')

    code("""
    if 'answers' in STEPS and not STOPPED:
        from colab.benchmark.evaluate import gold_for
        from colab.scoring import judges
        try:
            answered = scale_suite.answers(session, T2_RUNS['answers'],
                                           progress=notebook_progress(STEP_TITLES['scale_answers']), deadline=DEADLINE)
            display(HTML(notebook_html(render_step('scale_answers', render_paired(answered), suite='scale'))))
            qwen = judges.grade_with_generator(session, gold_for(ROOT, 'scale'), LOCAL_RESULTS / T2_RUNS['answers'],
                                               MAIN_RUN_ID, LOCAL_RESULTS, DRIVE_RESULTS, deadline=DEADLINE,
                                               progress=notebook_progress(STEP_TITLES['scale_qwen_grades']))
            display(HTML(notebook_html(render_step('scale_qwen_grades', render_judge_scores(qwen), suite='scale'))))
            display(HTML(notebook_table('Bước tiếp theo', [
                ('Chấm độc lập', f"10_DACNTT_Tier2_4_ChamDocLap.ipynb với MAIN_RUN_ID = '{MAIN_RUN_ID}'"),
            ])))
        except TimeLimit:
            STOPPED = stopped_at(STEP_TITLES['scale_answers'])
    """)

    return _write(destination, cells, '07_DACNTT_Tier2_1_Build.ipynb' if stage == 'build' else Path(destination).name, replace)


JUDGE_OPTIONS = r"""
# Tầng 2, chấm độc lập: Gemma 4 31B và gpt-oss-120b, hai mô hình khác họ Qwen, lần lượt chấm câu trả lời tập B mà
# 09_DACNTT_Tier2_3_TraLoi.ipynb đã lưu, và chấm lại câu trả lời B3.1, B3.2, B4 của lượt đo chính để so với bộ chấm Qwen.
# Không nạp Qwen. Mỗi mô hình chạy bằng vLLM trên GPU 80 GB và tải khoảng 65 GB; trọng số được xoá khi chấm xong.
# Phiên dừng sau MAX_HOURS; Run all lần nữa là chạy tiếp, lượt chấm đã lưu không phải chấm lại.
MAIN_RUN_ID = '{{MAIN_RUN_ID}}'   # lượt đo chính; 'auto': lượt của cùng DACNTT.zip
JUDGES = ('gemma4', 'gpt_oss')
MAX_HOURS = 22
STAGE = 'judges'
STEPS = ('judges',)
NEED_GENERATOR = NEED_MODELS = False
"""


def make_judges(destination: str | Path, replace: bool = False) -> Path:
    """The notebook of the independent judges (colab/scoring/judges.py): no generator, one judge model after the other."""
    cells, markdown, code = _cells()

    markdown(f'# DACNTT: Tầng 2 của benchmark, {DOMAIN} (chấm độc lập)')

    markdown('## Cấu hình')

    _config(code, '\n' + JUDGE_OPTIONS.strip().replace('{{MAIN_RUN_ID}}', MAIN_RUN_ID), profile='bf16')

    markdown('## Chuẩn bị môi trường')

    code(MOUNT_CELL)

    code('''
    from IPython.display import HTML, display
    from dacntt.core import TimeLimit, atomic_json, read_json
    from colab.runtime.demo import STEP_TITLES, notebook_html, notebook_progress, notebook_table, render_judges, render_step
    from colab.benchmark.evaluate import gold_for, step_runs
    from colab.scoring import judges
    from colab.tier2 import scale_suite

    DEADLINE = SESSION_STARTED + MAX_HOURS * 3600
    assert set(JUDGES) <= set(judges.JUDGES), f'JUDGES chỉ gồm các tên {tuple(judges.JUDGES)}.'
    plan_file = DRIVE_RESULTS / f'{MAIN_RUN_ID}_plan.json'
    assert plan_file.is_file(), f'Chưa có lượt đo {MAIN_RUN_ID}: chạy 01a_DACNTT_Benchmark_ChuanBi.ipynb trước.'
    plan = read_json(plan_file)
    RUNS = step_runs(MAIN_RUN_ID, plan['main_suite'], plan['pilot_suite'], plan['pilot_questions'],
                     plan.get('probe_set', 's38'), plan['multi_suite'],
                     None if plan['cm_suite'] == 'None' else plan['cm_suite'], None if plan.get('reason_suite', 'None') == 'None' else plan['reason_suite'])
    answers_folder = DRIVE_RESULTS / scale_suite.run_names(MAIN_RUN_ID)['answers']
    assert (answers_folder / 'comparison.json').is_file(), (
        'Chưa có câu trả lời tập B của lượt này: chạy 09_DACNTT_Tier2_3_TraLoi.ipynb trước.')
    TIER2 = (gold_for(ROOT, 'scale'), answers_folder)
    suites = {'main': plan['main_suite'], 'cm': plan['cm_suite'], 'multi': plan['multi_suite'],
              'reason': plan.get('reason_suite')}
    TIER1 = {step: (gold_for(ROOT, suites[step]), DRIVE_RESULTS / RUNS[step]) for step in judges.TIER1_STEPS
             if step in RUNS and (DRIVE_RESULTS / RUNS[step] / 'benchmark_rows.json').is_file()}
    display(HTML(notebook_table('Phiên chấm độc lập', [
        ('Lượt đo', MAIN_RUN_ID),
        ('Câu trả lời tầng 2', str(answers_folder)),
        ('Câu trả lời tầng 1 chấm lại', ', '.join(STEP_TITLES[step] for step in TIER1) or 'Không có'),
        ('Mô hình chấm', ', '.join(judges.JUDGES[name]['label'] for name in JUDGES)),
    ])))
    ''')

    markdown('## Chấm')

    code('''
    import shutil
    from colab.runtime.runtime import download_resource, local_folder, plan_resource

    STOPPED = None
    for name in JUDGES:
        spec = judges.JUDGES[name]

        def load(name=name, spec=spec):
            assert APPROVE_INSTALL and APPROVE_DOWNLOADS, 'Đặt APPROVE_INSTALL và APPROVE_DOWNLOADS = True để tải và chạy mô hình chấm.'
            resource = plan_resource(spec['kind'], spec['repo'], spec['revision'])
            display(HTML(notebook_table('Mô hình chấm', [
                (resource['repo'], f"revision {resource['revision'][:10]}, {resource['bytes'] / 1e9:.1f} GB"),
            ])))
            return judges.launch(name, download_resource(resource), LOCAL_RESULTS)

        try:
            judges.run_judge(name, TIER2, TIER1, LOCAL_RESULTS, DRIVE_RESULTS, MAIN_RUN_ID, load, deadline=DEADLINE,
                             progress=notebook_progress(f"Chấm bằng {spec['label']}"))
        except TimeLimit:
            STOPPED = f"Chấm bằng {spec['label']}"
            break
        # The grades are on Drive; the weights only take disk space the next judge needs.
        shutil.rmtree(local_folder(spec), ignore_errors=True)
    ''')

    markdown('## Kết quả')

    code('''
    tier1_rows = {step: read_json(folder / 'benchmark_rows.json') for step, (_, folder) in TIER1.items()}
    report = judges.build_report(DRIVE_RESULTS, MAIN_RUN_ID, tier1_rows)
    report_folder = DRIVE_RESULTS / judges.report_name(MAIN_RUN_ID)
    atomic_json(report_folder / 'report.json', report)
    display(HTML(notebook_html(render_step('scale_judges', render_judges(report), suite='scale'))))
    display(HTML(notebook_table('Tệp trên Drive', [
        ('Trạng thái', f'Dừng ở {STOPPED}; Run all lần nữa để chạy tiếp' if STOPPED else 'Đã chấm xong'),
        ('Báo cáo chấm độc lập', str(report_folder / 'report.json')),
        ('Báo cáo đầy đủ', 'Dựng ở phần cuối của 11_DACNTT_BaoCao.ipynb'),
    ])))
    ''')

    return _write(destination, cells, JUDGES_NOTEBOOK, replace)


def make_report(destination: str | Path, replace: bool = False) -> Path:
    """The report notebook: every table of a run, B0 to B7 and B6, with figures, from Drive; no model, CPU only."""
    cells, markdown, code = _cells()

    markdown(f'# DACNTT: Báo cáo benchmark, {DOMAIN}')

    markdown('## Cấu hình')

    _config(code, '\n' + REPORT_OPTIONS.strip().replace('{{MAIN_RUN_ID}}', MAIN_RUN_ID), profile='bf16')

    markdown('## Chuẩn bị môi trường')

    code(MOUNT_CELL)

    markdown('## Báo cáo')

    code('''
    from dacntt.rag.baselines import references
    from dacntt.core import read_json
    from colab.runtime.demo import (VARIANT_LABELS, notebook_html, notebook_table, render_baselines, render_benchmark_report,
                      render_judges, render_paired, render_scale_retrieval, render_stability, render_step, render_steps,
                      report_page)
    from colab.benchmark.evaluate import baseline_runs, gold_for, load_steps, stability, step_runs
    from colab.scoring.figures import baseline_figures, benchmark_figures
    from colab.scoring import judges
    from colab.tier2 import scale_suite

    plan_file = DRIVE_RESULTS / f'{MAIN_RUN_ID}_plan.json'
    assert plan_file.is_file(), f'Chưa có lượt đo {MAIN_RUN_ID}: chạy 01a_DACNTT_Benchmark_ChuanBi.ipynb trước.'
    plan = read_json(plan_file)
    RUNS = step_runs(MAIN_RUN_ID, plan['main_suite'], plan['pilot_suite'], plan['pilot_questions'],
                     plan.get('probe_set', 's38'), plan['multi_suite'],
                     None if plan['cm_suite'] == 'None' else plan['cm_suite'], None if plan.get('reason_suite', 'None') == 'None' else plan['reason_suite'])
    steps = load_steps(DRIVE_RESULTS, RUNS)
    count = lambda suite: len(gold_for(ROOT, suite))
    report = render_steps(steps, count(plan['main_suite']), plan['alpha'], count(plan['multi_suite']),
                          count(plan['cm_suite']) if 'cm' in RUNS else None)
    repeats = stability(DRIVE_RESULTS, RUNS)
    if repeats:
        report += render_step('stability', render_stability(repeats))
    figure_folder = DRIVE_RESULTS / f'{MAIN_RUN_ID}_figures'
    figures = benchmark_figures(steps, figure_folder, VARIANT_LABELS,
                                {'main': f"B3.1, {plan['main_suite']}", 'cm': f"B3.2, {plan['cm_suite']}",
                                 'multi': f"B4, {plan['multi_suite']}", 'reason': f"B4.2, {plan.get('reason_suite')}"})

    baselines_plan_file = DRIVE_RESULTS / f'{MAIN_RUN_ID}_baselines_plan.json'
    summaries = {}
    if baselines_plan_file.is_file():
        baselines_plan = read_json(baselines_plan_file)
        for suite in baselines_plan['suites']:
            folder = DRIVE_RESULTS / baseline_runs(MAIN_RUN_ID, MAIN_RUN_ID, suite)['baselines']
            if not (folder / 'comparison.json').is_file():
                report += render_step('baselines', note='Chưa chạy xong.', suite=suite)
                continue
            summary = read_json(folder / 'comparison.json')
            listed = [row for row in references() if row[0] in summary['variants']]
            report += render_step('baselines', render_baselines(listed, baselines_plan['system_methods'])
                                  + render_paired(summary) + render_benchmark_report(summary), suite=suite)
            summaries[str(suite)] = summary
        figures += baseline_figures(summaries, figure_folder, VARIANT_LABELS) if summaries else []
    else:
        report += render_step('baselines', note='Chưa chạy DACNTT_Baselines.ipynb.')

    tier2 = scale_suite.run_names(MAIN_RUN_ID)
    if (DRIVE_RESULTS / tier2['retrieval'] / 'scale_retrieval.json').is_file():
        report += render_step('scale_retrieval', render_scale_retrieval(
            read_json(DRIVE_RESULTS / tier2['retrieval'] / 'scale_retrieval.json')), suite='scale')
    if (DRIVE_RESULTS / tier2['refusal'] / 'comparison.json').is_file():
        refusal = read_json(DRIVE_RESULTS / tier2['refusal'] / 'comparison.json')
        report += render_step('scale_refusal', render_paired(refusal) + render_benchmark_report(refusal), suite='scale')
    judged_file = DRIVE_RESULTS / judges.report_name(MAIN_RUN_ID) / 'report.json'
    if judged_file.is_file():
        report += render_step('scale_judges', render_judges(read_json(judged_file)), suite='scale')

    report_file = DRIVE_RESULTS / f'{MAIN_RUN_ID}_report.html'
    report_file.write_text(report_page(f'Benchmark {MAIN_RUN_ID}', report), encoding='utf-8')
    display(HTML(notebook_html(report)))
    display(HTML(notebook_table('Tệp trên Drive', [
        ('Báo cáo', str(report_file)),
        ('Hình', f'{len(figures)} tệp PNG trong {figure_folder}'),
        ('Phiếu chấm tay', f"human_review.csv, claim_review.csv trong {DRIVE_RESULTS / RUNS['main']}; "
                           f"safety_review.csv trong {DRIVE_RESULTS / RUNS['safety']}"),
    ])))
    ''')

    return _write(destination, cells, REPORT_NOTEBOOK, replace)
