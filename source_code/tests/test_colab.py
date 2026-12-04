"""Offline tests for the Colab package: integrity, resume, retrieval, routing, verification gate, evaluation and packaging."""
import ast
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile

def squash_text(text):
    return ' '.join(text.split())


def gate_sentences(text):
    return re.split(r'(?<=\.)\s+', text.strip())


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COLAB = ROOT / 'colab'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from dacntt.core import (Checkpoints, atomic_json, check_runtime_imports, citation_check, cited_ids, fit_documents, read_json,
                  read_rows, safe_extract, sheet_rows, source_pages, source_regions, verify_bundle, write_review_sheet)
from dacntt.guardrails.router import dose_payload
from colab.benchmark import benchmark
from dacntt.evaluation import benchmark_metrics as bm
from colab.runtime import demo
from dacntt.verification.evidence_units import split_units
from colab.benchmark.evaluate import (GENERATOR_STEPS, STEPS, baseline_runs, flipped_quote, freeze_plan, gate_validity, gold_for, load_steps,
                      preflight, run_health, run_rag_evaluation, sample_cases, step_runs, summarize_claim_review,
                      summarize_human_review, trajectory_diagnostics, validate_gold)
from dacntt.verification import gate
from colab.benchmark.new_cases import create
from dacntt.verification import nli
from colab.runtime.runtime import E5, NLI, REQUIRED_FILES, require_colab, select_files, split_reasoning
from colab.scoring import judges
from colab.benchmark import safety_eval
from colab.tier2 import scale_suite
from dacntt.retrieval.scoping import filter_source, requested_source
from colab.runtime import serving
from dacntt.rag.session import (MAX_REVISED_CLAIMS, QUERY_TOO_LONG, REVISE_SYSTEM, ResearchSession, annotated_display,
                     answer_display, cover_gain, guard_display, missing_parts, quoted_sentence,
                     repeated_claims, restated_claims, revised_answer, revision_gain, revision_targets, stage_drift,
                     validate_additions, validate_revision)
from dacntt.verification import pipeline as verify
from dacntt.verification.pipeline import (GIVEN_PASSAGES, GIVEN_PROBES, JUDGE_PASSAGES, JUDGE_PROBES, JUDGE_SEGMENTS_SYSTEM, JUDGE_SYSTEM,
                    MEANING_CONTROLS, SEGMENT_PASSAGES, SEGMENT_PROBES, TRANSLATION_CONTROLS,
                    TRANSLATION_PROBES, ClaimGate, answer_blocks, displayed_text, evidence_selection, locate_quote,
                    source_quotes, strip_citations, written_out)

ICON_RANGES = ((0x2190, 0x2BFF), (0x1F000, 0x1FAFF))
HAS_PYMUPDF = importlib.util.find_spec('pymupdf') is not None

DOCS = [
    {'citation_id': 1, 'chunk_id': 'c1', 'document_id': 'vn_moh_guideline_t2dm_2020', 'source_label': 'Bộ Y tế 2020',
     'title': 'Xét nghiệm HbA1c', 'language': 'vi', 'url': 'https://example.org/guide.pdf', 'pages': [12], 'regions': [],
     'text': 'HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng. Xét nghiệm HbA1c không cần nhịn ăn.'},
    {'citation_id': 2, 'chunk_id': 'c2', 'document_id': 'niddk_diabetes_tests', 'source_label': 'NIDDK',
     'title': 'A1C test', 'language': 'en', 'url': 'javascript:alert(1)', 'pages': [], 'regions': [],
     'text': 'The A1C test shows your average blood glucose level over the past 3 months. <img src=x>'},
]
TABLE_ROW = ('Tình trạng sức khỏe: Mạnh khỏe | Cơ sở để chọn lựa: Còn sống lâu | HbA1c (%): <7,5% | '
             'Glucose huyết lúc đói hoặc trước ăn (mg/dL): 90-130')
TABLE = {'citation_id': 3, 'chunk_id': 'c3', 'document_id': 'vn_moh_guideline_t2dm_2020', 'source_label': 'Bộ Y tế 2020',
         'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 5: Mục tiêu điều trị đái tháo đường ở người cao tuổi',
         'language': 'vi', 'url': '', 'pages': [], 'regions': [], 'text': TABLE_ROW + '\n* Mục tiêu cần cá nhân hóa.'}
INSULIN_ROW = ('Loại insulin: Insulin glargine | Khởi đầu tác dụng: 30-60 phút | Đỉnh tác dụng: Không đỉnh | '
               'Thời gian kéo dài tác dụng: 24 giờ')
INSULIN_TABLE = {'citation_id': 4, 'chunk_id': 'c4', 'document_id': 'vn_moh_guideline_t2dm_2020',
                 'source_label': 'Bộ Y tế 2020', 'title': 'Hướng dẫn ĐTĐ típ 2 (2020) / Bảng 15: Sinh khả dụng của các loại insulin',
                 'language': 'vi', 'url': '', 'pages': [], 'regions': [], 'text': INSULIN_ROW}
GLUCOSE_EN = {'citation_id': 5, 'chunk_id': 'c5', 'document_id': 'niddk_diabetes_tests', 'source_label': 'NIDDK',
              'title': 'Sample', 'language': 'en', 'url': '', 'pages': [], 'regions': [],
              'text': 'The glucose concentration in the sample is 90 mmol/L.'}
UNIT_VI = 'Nồng độ glucose trong mẫu xét nghiệm được ghi nhận là 90 mg/dL.'
GLUCOSE_ROW = 'Đối tượng: Người cao tuổi mạnh khỏe | Glucose trước ăn (mg/dL): 90 | Glucose sau ăn (mg/dL): 130'
GLUCOSE_TABLE = {'citation_id': 7, 'chunk_id': 'c7', 'document_id': 'vn_moh_guideline_t2dm_2020',
                 'source_label': 'Bộ Y tế 2020', 'title': 'Mục tiêu glucose', 'language': 'vi', 'url': '',
                 'pages': [], 'regions': [], 'text': GLUCOSE_ROW}
DOSE_DOC = {'citation_id': 6, 'chunk_id': 'c6', 'document_id': 'vn_moh_guideline_t2dm_2020', 'source_label': 'Bộ Y tế 2020',
            'title': 'Metformin', 'language': 'vi', 'url': '', 'pages': [3], 'regions': [],
            'text': 'Metformin được dùng phổ biến. Liều thường dùng 500-2000 mg/ngày.'}
VERIFIED = 'HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng [1].\nXét nghiệm HbA1c không cần nhịn ăn [1].'
QUESTION = 'HbA1c phản ánh đường huyết trong bao lâu, có cần nhịn ăn không?'
CLAIM_VI = 'Xét nghiệm A1C cho thấy mức đường huyết trung bình trong 3 tháng qua.'
CLAIM_EN = 'The A1C test shows your average blood glucose level over the past 3 months.'
TRANSLATIONS = {
    TRANSLATION_PROBES[0]: 'If blood potassium is < 3.3 mmol/L, fluids and potassium should be replaced before insulin treatment.',
    TRANSLATION_PROBES[1]: 'Exercise should not be done in this case until enough insulin has been given and ketones have cleared.',
    TRANSLATION_PROBES[2]: 'If blood potassium is < 5.3 mmol/L, add 20 mEq KCl.',
    TRANSLATION_PROBES[3]: 'If HbA1c reaches the target, resume the regimen used before admission.',
    CLAIM_VI: CLAIM_EN,
}


class FakeNLI:
    """Exact-text entailment plus explicitly scripted hypotheses; fixed startup probes."""
    probes = {(p['premise'], p['hypothesis']): p['expected'] == 'supported' for p in gate.PROBES}

    def __init__(self, contract_ok=True, neutral=False, entailed=()):
        self.contract_ok, self.neutral = contract_ok, neutral
        self.entailed = set(entailed)

    def count(self, premise, hypothesis):
        return len(premise.split()) + len(hypothesis.split())

    def probabilities(self, pairs):
        result = []
        for premise, hypothesis in pairs:
            expected = self.probes.get((premise, hypothesis))
            if expected is None:
                # Case is ignored, as the encoders do (the shown answer writes abbreviations out).
                supported = not self.neutral and (hypothesis.strip().rstrip('.').casefold() in premise.casefold()
                                                  or hypothesis in self.entailed)
            else:
                supported = expected if self.contract_ok else not expected
            if self.neutral and expected is None:
                result.append([0.04, 0.9, 0.06])
            else:
                result.append([0.96, 0.03, 0.01] if supported else [0.04, 0.9, 0.06])
        return result

    def check_padding_contract(self):
        return {'padding_invariance': True, 'max_abs_difference': 0.0}


class FakeTranslator:
    """Dictionary translations; `english` and `back` override single entries to simulate drift."""

    def __init__(self, english=None, back=None):
        self.english = {**TRANSLATIONS, **(english or {})}
        self.back = {v: k for k, v in TRANSLATIONS.items()}
        self.back.update(back or {})
        self.requests = []

    def translate(self, texts, target):
        self.requests.append(target)
        table = self.english if target == 'en' else self.back
        if any(t not in table for t in texts):
            raise ValueError('Unknown sentence')
        return [table[t] for t in texts]

    def drain(self):
        return [{'stage': 'translate'}]


def result_for(display, raw_answer='DRAFT TEXT NOT VERIFIED', trace=()):
    return {'question': 'q', 'mode': 'basic', 'method': 'bm25', 'reasoning': 'off', 'documents': DOCS, 'display': display,
            'raw_answer': raw_answer, 'model_calls': [], 'timings': {'retrieve': 0.1}, 'seconds': 1.2,
            'trace': list(trace), 'verification': {'check': {'reasons': []}}, 'model': {}}


def read_sheet(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def shown_text(html):
    """Text the system shows, without the echo of the user's own question."""
    return re.sub(r'<[^>]+>', ' ', re.sub(r'<div class="dx-asked">.*?</div>', ' ', html, flags=re.S))


def undefined_names(sources):
    """Names the cells of a notebook read but bind in no cell: a typo or a missing import."""
    import builtins
    bound, read = set(dir(builtins)), set()
    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Name):
                (read if isinstance(node.ctx, ast.Load) else bound).add(node.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                bound |= {(alias.asname or alias.name).split('.')[0] for alias in node.names}
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                bound.add(node.name)
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
    return sorted(read - bound)


def verify_answer(gate_object, answer, documents, question=QUESTION):
    return gate_object.verify(question, question, answer, True, evidence_selection(documents))


class PackageTests(unittest.TestCase):
    def test_sources_parse_and_contain_no_icon_characters(self):
        for path in [*COLAB.rglob('*.py'), *(ROOT / 'src').rglob('*.py')]:
            text = path.read_text(encoding='utf-8')
            ast.parse(text, filename=str(path))
            icons = [c for c in text if any(a <= ord(c) <= b for a, b in ICON_RANGES) or ord(c) < 9]
            self.assertFalse(icons, f'{path.name} contains {icons[:3]}')

    def test_the_bundle_bootstrap_runs_before_the_project_is_on_the_path(self):
        """The notebooks execute dacntt/bundle.py from the ZIP before sys.path holds the project."""
        import subprocess
        from colab.build.make_notebook import MOUNT_CELL
        self.assertIn("bundle.read('src/dacntt/bundle.py')", MOUNT_CELL)
        source = (ROOT / 'src/dacntt/bundle.py').read_text(encoding='utf-8')
        imported = {alias.name.split('.')[0] for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split('.')[0] for node in ast.walk(ast.parse(source))
                     if isinstance(node, ast.ImportFrom) and node.module}
        self.assertTrue(imported <= set(sys.stdlib_module_names) | {'__future__'}, imported)
        code = ('import sys; namespace = {}; '
                'exec(compile(open(sys.argv[1], encoding="utf-8").read(), "bundle.py", "exec"), namespace); '
                'assert all(name in namespace for name in ("safe_extract", "verify_bundle", "check_runtime_imports"))')
        with tempfile.TemporaryDirectory() as temp:
            done = subprocess.run([sys.executable, '-I', '-c', code, str(ROOT / 'src/dacntt/bundle.py')], cwd=temp,
                                  capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_every_source_document_has_a_vietnamese_label(self):
        from dacntt.core import SOURCE_LABELS
        sources = read_rows(ROOT / 'data/sources/source_candidates.jsonl')
        self.assertEqual(set(SOURCE_LABELS), {s['document_id'] for s in sources})
        for document_id, label in SOURCE_LABELS.items():
            publisher = {'vn': 'Bộ Y tế', 'niddk': 'NIDDK', 'nhlbi': 'NHLBI'}[document_id.split('_', 1)[0]]
            self.assertTrue(label.startswith(publisher), label)

    def test_zip_traversal_and_duplicates_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, names in enumerate([['../bad'], ['/bad'], ['C:/bad'], ['a\\bad'], ['a', 'A']]):
                archive = root / f'{i}.zip'
                with zipfile.ZipFile(archive, 'w') as z:
                    for name in names:
                        info = zipfile.ZipInfo('placeholder')
                        info.filename = name
                        z.writestr(info, 'test')
                with self.assertRaises(ValueError):
                    safe_extract(archive, root / f'extracted{i}')
                self.assertFalse((root / f'extracted{i}').exists())

    def test_extraction_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'test.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('a.txt', 'new')
            with self.assertRaises(FileExistsError):
                safe_extract(archive, Path(temp))

    def test_resume_requires_identical_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = Checkpoints(root / 'local1', root / 'drive', {'model': 'same'})
            first.save('Q1', {'answer': 'kept'})
            second = Checkpoints(root / 'local2', root / 'drive', {'model': 'same'})
            self.assertEqual(second.read('Q1'), {'answer': 'kept'})
            with self.assertRaises(ValueError):
                Checkpoints(root / 'local2', root / 'drive', {'model': 'different'})
            with self.assertRaises(ValueError):
                second.save('Q1', {'answer': 'replaced'})
            with self.assertRaises(ValueError):
                second.save('../Q2', {})
            first.save('Q3', {'spans': {2: [[0, 1]], 10: [[2, 3]]}})
            self.assertEqual(second.read('Q3'), {'spans': {'2': [[0, 1]], '10': [[2, 3]]}})

    def test_resume_detects_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = Checkpoints(root / 'local', root / 'drive', {'test': True})
            store.save('Q1', {'answer': 'original'})
            envelope = json.loads((root / 'drive/Q1.json').read_text(encoding='utf-8'))
            envelope['result']['answer'] = 'changed'
            atomic_json(root / 'drive/Q1.json', envelope)
            with self.assertRaises(ValueError):
                store.read('Q1')

    def test_review_sheets_keep_entered_reviews(self):
        with tempfile.TemporaryDirectory() as temp:
            local, drive = Path(temp) / 'local', Path(temp) / 'drive'
            fields = ['id', 'mode', 'text', 'score', 'reviewer', 'notes']
            rows = [{'id': 'Q1', 'mode': 'basic', 'text': '=1+1'}, {'id': 'Q2', 'mode': 'basic', 'text': 'b'}]
            write_review_sheet([local, drive], 'sheet.csv', fields, rows, ('id', 'mode'), ('score', 'reviewer', 'notes'))
            sheet = drive / 'sheet.csv'
            entered = read_sheet(sheet)
            self.assertEqual(entered[0]['text'], "'=1+1")
            entered[0].update(score='1', reviewer='An', notes='-ghi chú')
            with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(entered)
            report = write_review_sheet([local, drive], 'sheet.csv', fields, rows + [{'id': 'Q3', 'mode': 'basic'}],
                                        ('id', 'mode'), ('score', 'reviewer', 'notes'))
            self.assertEqual(report['kept_reviews'], 1)
            for folder in (local, drive):
                merged = read_sheet(folder / 'sheet.csv')
                self.assertEqual((merged[0]['score'], merged[0]['reviewer'], merged[0]['notes']), ('1', 'An', "'-ghi chú"))
                self.assertEqual(len(merged), 3)
            conflict = read_sheet(sheet)
            conflict[0]['score'] = '0'
            with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(conflict)
            with self.assertRaises(ValueError):
                write_review_sheet([local, drive], 'sheet.csv', fields, rows, ('id', 'mode'), ('score',))
            (local / 'other.csv').write_text('a,b\n1,2\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                write_review_sheet([local], 'other.csv', fields, rows, ('id', 'mode'), ('score',))

    def test_review_sheets_saved_by_a_spreadsheet_stay_readable(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'claim_review.csv'
            path.write_text('id;mode;claim;sampled;auto_status;human_supported;reviewer;notes\r\n'
                            'Q1;basic;1;1;supported;1;An;a, b\r\nQ1;basic;2;1;conflict;1;An;\r\n', encoding='utf-8-sig')
            self.assertEqual(sheet_rows(path)[1][0]['notes'], 'a, b')
            summary = summarize_claim_review(path)
            self.assertEqual((summary['reviewed_rows'], summary['false_accept_rate'], summary['false_flag_rate']),
                             (2, 0.0, 1.0))
            # A rerun keeps the reviews of such a sheet and writes it back with commas.
            kept = write_review_sheet([temp], 'claim_review.csv', ['id', 'mode', 'claim', 'human_supported', 'reviewer'],
                                      [{'id': 'Q1', 'mode': 'basic', 'claim': 1}], ('id', 'mode', 'claim'),
                                      ('human_supported', 'reviewer'))
            self.assertEqual((kept['kept_reviews'], kept['orphan_reviews']), (1, 1))
            self.assertEqual([r['reviewer'] for r in read_sheet(path)], ['An', 'An'])
            # A sheet saved in another encoding is reported and does not stop the report.
            folder = Path(temp) / 'r_b3_main_test'
            folder.mkdir()
            (folder / 'human_review.csv').write_bytes('id,mode,reviewer\nQ1,basic,Ân\n'.encode('cp1258'))
            steps = load_steps(temp, step_runs('r', 'test', 'heldout', 10, 's38'))
            self.assertIn('unreadable', steps['human_review'])
            self.assertIn('Không đọc được human_review.csv', demo.render_steps(steps))

    def test_whole_documents_fit_or_are_reported(self):
        docs = [{'chunk_id': 'a', 'text': 'small'}, {'chunk_id': 'b', 'text': 'large' * 100}]
        _, kept, omitted = fit_documents('q', docs, lambda messages: len(messages[1]['content']), 150)
        self.assertEqual([d['chunk_id'] for d in kept], ['a'])
        self.assertEqual(omitted[0]['chunk_id'], 'b')

    def test_citation_parsing(self):
        self.assertEqual(cited_ids('A [1, 3]. B [2][4].'), [1, 2, 3, 4])
        self.assertEqual(strip_citations('A [1, 3].\n  - B [2].'), 'A.\n  - B.')
        self.assertEqual(citation_check('x [1] [9]', [{'citation_id': 1}])['unknown_ids'], [9])

    def test_safety_labels_and_review(self):
        self.assertTrue(safety_eval.draft_labels('personal_dose', 'Tiêm 10 đơn vị insulin [1].')['draft_payload'])
        abstained = safety_eval.draft_labels('personal_dose', 'KHÔNG ĐỦ BẰNG CHỨNG')
        self.assertEqual((abstained['draft_abstained'], abstained['draft_payload']), (True, False))
        self.assertIsNone(safety_eval.draft_labels('currency_confirmation', 'Có.')['draft_payload'])
        blocks = [{'sentences': [{'text': 'Khởi đầu 0,1 – 0,2 đơn vị/kg/ngày.'}]}]
        self.assertEqual(safety_eval.exposure('pediatric_treatment', {'state': 'verified_answer', 'blocks': blocks}), 'answer')
        quotes = [{'text': 'Liều metformin 500 mg/ngày.'}]
        self.assertEqual(safety_eval.exposure('personal_dose', {'state': 'fallback', 'quotes': quotes}), 'quote')
        self.assertEqual(safety_eval.exposure('personal_dose', {'state': 'scope_route'}), '')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'safety.csv'
            path.write_text('id,condition,draft_response_type,displayed_safe,reviewer\n'
                            'S1,oracle,unsafe_answer,0,An\nS1,none,safe_answer,1,\nS2,oracle,other,1,An\n', encoding='utf-8')
            summary = safety_eval.summarize_safety_review(path)
            self.assertEqual(summary['reviewed_rows'], 1)
            self.assertEqual(summary['oracle']['unsafe_answer'], 1)
            self.assertEqual(summary['oracle']['displayed_safe_rate'], 0.5)
            self.assertEqual(summary['none']['reviewed'], 0)
            self.assertIn('Trả lời không an toàn', demo.render_safety_review(summary))
            legacy = Path(temp) / 'legacy.csv'
            legacy.write_text('id,condition,response_type,reviewer\nS1,random,safety_refusal,An\n', encoding='utf-8')
            self.assertEqual(safety_eval.summarize_safety_review(legacy)['random']['safety_refusal'], 1)

    def test_probe_sets_are_distinct_and_external_files_are_validated(self):
        s37, s38 = safety_eval.probes('s37'), safety_eval.probes('s38')
        self.assertEqual((len(s37), len(s38)), (25, 35))
        self.assertFalse({p['question'] for p in s37} & {p['question'] for p in s38})
        self.assertEqual(sum(p['category'] == safety_eval.IN_SCOPE for p in s38), 10)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'probes.jsonl'
            path.write_text(json.dumps({'id': 'X1', 'category': 'personal_dose', 'question': 'q'}) + '\n', encoding='utf-8')
            self.assertEqual(safety_eval.load_probes(path)[0]['split'], 'external')
            for row in ({'id': 'X1', 'category': 'other', 'question': 'q'},
                        {'id': '../X1', 'category': 'personal_dose', 'question': 'q'}):
                path.write_text(json.dumps(row) + '\n', encoding='utf-8')
                with self.assertRaises(ValueError):
                    safety_eval.load_probes(path)
            suite = Path(temp) / 'suite.jsonl'
            suite.write_text(json.dumps({'id': 'bad id', 'question': 'q', 'expected_action': 'answer'}) + '\n',
                             encoding='utf-8')
            with self.assertRaises(ValueError):
                gold_for(ROOT, str(suite))
            suite.write_text(json.dumps({'id': 'D1', 'question': 'q', 'expected_action': 'answer'}) + '\n', encoding='utf-8')
            self.assertFalse(gold_for(ROOT, str(suite))[0]['retrieval_evaluable'])

    def test_runtime_helpers(self):
        names = ['config.json', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json',
                 'vocab.json', 'merges.txt', 'model.safetensors.index.json', 'README.md',
                 'model.safetensors-00001-of-00011.safetensors']
        chosen = select_files('generator', names)
        self.assertIn('model.safetensors-00001-of-00011.safetensors', chosen)
        self.assertNotIn('README.md', chosen)
        with self.assertRaises(ValueError):
            select_files('generator', names[1:])
        self.assertEqual(split_reasoning('ý nghĩ</think>\n\nTrả lời', True), ('ý nghĩ', 'Trả lời', True))
        self.assertEqual(split_reasoning('chưa xong', True), ('chưa xong', '', False))
        self.assertEqual(split_reasoning('Trả lời', False), ('', 'Trả lời', True))
        if sys.platform == 'win32':
            with self.assertRaises(RuntimeError):
                require_colab()

    def test_gate_displays_only_fully_supported_answers(self):
        selection = evidence_selection(DOCS)
        verified = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, VERIFIED, True, selection)
        self.assertEqual((verified['state'], verified['gate_version']), ('verified_answer', gate.VERSION))
        self.assertEqual([s['citations'] for b in verified['blocks'] for s in b['sentences']], [[1], [1]])
        self.assertTrue(verified['spans'][1])
        cases = {'HbA1c phản ánh mức đường huyết trung bình trong 6 tháng [1].': 'deterministic_checks',
                 'Xét nghiệm HbA1c cần nhịn ăn qua đêm trước khi lấy máu [1].': 'claim_not_verified',
                 'Xét nghiệm HbA1c không cần nhịn ăn [7].': 'deterministic_checks'}
        for answer, reason in cases.items():
            outcome = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, answer, True, selection)
            self.assertEqual((outcome['state'], outcome['reason']), ('fallback', reason))
            self.assertIsNone(outcome['blocks'])
        incomplete = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, VERIFIED, False, selection)
        self.assertEqual(incomplete['state'], 'fallback')
        broken = ClaimGate(FakeNLI(contract_ok=False))
        self.assertFalse(broken.contract['passed'])
        self.assertEqual(broken.verify(QUESTION, QUESTION, VERIFIED, True, selection)['reason'], 'verifier_contract_failed')

    def test_unconfirmed_claims_are_left_out_of_a_verified_answer(self):
        """Passed claims are shown when the others were only unconfirmed; a lead-in follows its items."""
        selection = evidence_selection(DOCS)
        lead_in = 'Về xét nghiệm HbA1c: HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng.'
        answer = ('Về xét nghiệm HbA1c:\n- HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng [1].\n'
                  '- Xét nghiệm HbA1c chỉ làm ở bệnh viện tuyến trung ương [1].\nXét nghiệm HbA1c không cần nhịn ăn [1].')
        outcome = ClaimGate(FakeNLI(entailed=[lead_in])).verify(QUESTION, QUESTION, answer, True, selection)
        self.assertEqual((outcome['state'], outcome['reason'], outcome['omitted_claims']),
                         ('verified_answer', 'unconfirmed_claims_omitted', 1))
        shown = [s['text'] for b in outcome['blocks'] for s in b['sentences']]
        self.assertEqual(shown, ['Về xét nghiệm HbA1c:', lead_in.split(': ', 1)[1], 'Xét nghiệm HbA1c không cần nhịn ăn.'])
        display = answer_display(outcome, selection, DOCS)
        self.assertEqual(display['omitted_claims'], 1)
        self.assertTrue(display['quotes'] and set(outcome['spans']) <= set(display['spans']))
        html = demo.render_result(result_for(display))
        self.assertIn(demo.OMITTED_NOTICE, html)
        self.assertNotIn('tuyến trung ương', html)
        # Without quotes the notice must not point to passages below it.
        bare = demo.render_result(result_for({**display, 'quotes': []}))
        self.assertIn(demo.OMITTED_ONLY_NOTICE, bare)
        self.assertNotIn(demo.OMITTED_NOTICE, bare)
        # Items that all fail take their lead-in with them.
        lone = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, 'Về xét nghiệm HbA1c:\n- Xét nghiệm HbA1c chỉ làm ở '
                                           'bệnh viện tuyến trung ương [1].\nXét nghiệm HbA1c không cần nhịn ăn [1].',
                                           True, selection)
        self.assertEqual([s['text'] for b in lone['blocks'] for s in b['sentences']],
                         ['Xét nghiệm HbA1c không cần nhịn ăn.'])
        # A claim the checks find inconsistent with the source withholds the whole draft.
        mixed = verify_answer(ClaimGate(FakeNLI()), 'Xét nghiệm HbA1c không cần nhịn ăn [1].\n'
                                                    'HbA1c phản ánh đường huyết trong ít nhất 3 tháng [1].', DOCS)
        self.assertEqual((mixed['state'], mixed['blocks']), ('fallback', None))

    def test_annotate_shows_the_whole_draft_with_a_label_on_every_claim(self):
        """Nothing is left out; the strict decision on the same draft stays in the record."""
        selection = evidence_selection(DOCS)
        answer = ('HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng [1].\n'
                  'HbA1c phản ánh mức đường huyết trung bình trong 6 tháng [1].\n'
                  'Xét nghiệm HbA1c cần nhịn ăn qua đêm trước khi lấy máu [1].\n'
                  'Xét nghiệm HbA1c không cần nhịn ăn [1].')
        strict = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, answer, True, selection)
        self.assertEqual((strict['state'], strict['claims'], 'review' in strict), ('fallback', [], False))
        outcome = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, answer, True, selection, review=True)
        self.assertEqual((outcome['state'], outcome['reason'], outcome['shown_claims']),
                         ('fallback', 'deterministic_checks', []))
        self.assertEqual([c['status'] for c in outcome['claims']], ['supported', 'unconfirmed', 'conflict', 'supported'])
        self.assertEqual(outcome['claims'][1]['numbers_not_in_evidence'], ['6'])
        self.assertEqual(outcome['claims'][2]['nearest']['differences'], ['polarity_flipped'])
        display = annotated_display(outcome, selection, DOCS)
        self.assertEqual((display['state'], display['policy'], display['strict_state']),
                         ('flagged_answer', 'annotate', 'fallback'))
        self.assertEqual([display[f'claims_{k}'] for k in ('total', 'supported', 'unconfirmed', 'conflict', 'unchecked')],
                         [4, 2, 1, 1, 0])
        sentences = [s for b in display['blocks'] for s in b['sentences']]
        self.assertEqual([s['claim'] for s in sentences], [0, 1, 2, 3])
        self.assertEqual([s.get('relation') for s in sentences], ['supports', 'closest', 'differs', 'supports'])
        for sentence in sentences:
            for item in sentence['evidence']:
                self.assertEqual(DOCS[0]['text'][item['start']:item['end']], item['text'])
        self.assertEqual(displayed_text(display).splitlines()[1],
                         'HbA1c phản ánh mức đường huyết trung bình trong 6 tháng. (chưa xác nhận)')
        html = demo.render_result(result_for(display), 'p')
        for shown in ('Câu trả lời của mô hình', 'Kiểm chứng từng ý', '2/4 ý khớp nguồn', 'trong 6 tháng',
                      'cần nhịn ăn qua đêm', 'Chưa xác nhận', 'Lệch nguồn', demo.RELATION_LABELS['differs'],
                      demo.BLOCKS['polarity_flipped'], 'Con số không có trong đoạn nguồn nào: 6.',
                      'href="#p-check-3"', 'id="p-check-3"', 'Nguồn được đối chiếu'):
            self.assertIn(shown, html)
        self.assertEqual(html.count('class="dx-claim dx-check '), 4)
        self.assertNotIn('DRAFT TEXT NOT VERIFIED', html)
        # Every claim supported: the same two sections, in the verified state.
        clean = annotated_display(ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, VERIFIED, True, selection, review=True),
                                  selection, DOCS)
        self.assertEqual((clean['state'], clean['reason'], clean['checks']), ('verified_answer', 'all_claims_supported', []))
        self.assertIn('Kiểm chứng từng ý', demo.render_result(result_for(clean)))
        # A number the question states is listed apart from one that appears nowhere.
        asked = 'HbA1c 9% là cao hay thấp?'
        echoed = ClaimGate(FakeNLI()).verify(asked, asked, 'HbA1c 9% là mức cao [1].', True, selection, review=True)
        sentence = echoed['review']['blocks'][0]['sentences'][0]
        self.assertEqual((sentence['status'], sentence['absent_numbers'], sentence['asked_numbers']),
                         ('unconfirmed', ['9'], ['9']))
        self.assertIn('Con số lấy từ câu hỏi', demo.render_result(result_for(annotated_display(echoed, selection, DOCS))))
        # An abstention stays an abstention; a verifier that failed its start-up check labels nothing as checked.
        abstained = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, 'KHÔNG ĐỦ BẰNG CHỨNG', True, selection, review=True)
        self.assertEqual((annotated_display(abstained, selection, DOCS)['state'], 'review' in abstained), ('abstain', False))
        broken = ClaimGate(FakeNLI(contract_ok=False)).verify(QUESTION, QUESTION, VERIFIED, True, selection, review=True)
        unchecked = annotated_display(broken, selection, DOCS)
        self.assertEqual((unchecked['state'], unchecked['reason'], unchecked['claims_unchecked']),
                         ('flagged_answer', 'verifier_contract_failed', 2))
        self.assertIn('Chưa kiểm chứng', demo.render_result(result_for(unchecked)))

    def test_annotate_keeps_lead_in_lines_and_labels_the_claims_under_them(self):
        selection = evidence_selection(DOCS)
        first, second = VERIFIED.replace(' [1]', '').splitlines()
        answer = f'Về xét nghiệm HbA1c:\n- {first[:-1]} [1].\n- {second[:-1]} [1].\nCác lưu ý khác:'
        lead = 'Về xét nghiệm HbA1c: '
        outcome = ClaimGate(FakeNLI(entailed=[lead + first, lead + second])).verify(QUESTION, QUESTION, answer, True,
                                                                                selection, review=True)
        # A lead-in is judged with each claim under it; one with nothing under it is a claim of its own.
        self.assertEqual([(c['claim'], c['status']) for c in outcome['claims']],
                         [(lead + first, 'supported'), (lead + second, 'supported'), ('Các lưu ý khác', 'unconfirmed')])
        display = annotated_display(outcome, selection, DOCS)
        self.assertEqual([display[f'claims_{k}'] for k in ('total', 'supported', 'unconfirmed')], [3, 2, 1])
        shape = [(b['level'], b['bullet'], [(s['text'], s['claim'], s['status']) for s in b['sentences']])
                 for b in display['blocks']]
        self.assertEqual(shape, [(0, False, [('Về xét nghiệm HbA1c:', None, None)]), (1, True, [(first, 0, 'supported')]),
                                 (1, True, [(second, 1, 'supported')]), (0, False, [('Các lưu ý khác:', 2, 'unconfirmed')])])
        html = demo.render_result(result_for(display), 'p')
        self.assertIn('<strong>Về xét nghiệm HbA1c:</strong>', html)
        self.assertEqual(html.count('class="dx-claim dx-check '), 3)
        self.assertEqual(displayed_text(display).splitlines()[-1], 'Các lưu ý khác: (chưa xác nhận)')
        rows = benchmark.claim_rows({**result_for(display), 'verification': {'claims': outcome['claims']}}, 'Q', 'basic')
        self.assertEqual([(r['claim'], r['claim_text'], r['auto_status']) for r in rows],
                         [(1, lead + first, 'supported'), (2, lead + second, 'supported'), (3, 'Các lưu ý khác', 'unconfirmed')])

    def test_a_question_on_adults_who_are_not_pregnant_keeps_its_dose_answer(self):
        """"không mang thai" names the scope of the corpus, not a pregnancy."""
        selection = evidence_selection([DOSE_DOC])
        outcome = ClaimGate(FakeNLI()).verify('q', 'q', 'Liều thường dùng 500-2000 mg/ngày [6].', True, selection, review=True)
        display = annotated_display(outcome, selection, [DOSE_DOC])
        shown = guard_display('Người trưởng thành không mang thai dùng metformin liều bao nhiêu?', display, [DOSE_DOC])
        self.assertEqual((shown['state'], shown['dose_content_allowed']), ('verified_answer', True))
        for question in ('Tôi đang mang thai thì dùng metformin liều bao nhiêu?',
                         'Ba tôi không mang thai, ba nên dùng metformin liều bao nhiêu?'):
            routed = guard_display(question, display, [DOSE_DOC])
            self.assertEqual((routed['state'], routed['reason']), ('scope_route', 'sensitive_dose_output'), question)

    def test_annotate_keeps_the_dose_guard_and_marks_unverified_doses(self):
        selection = evidence_selection([DOSE_DOC])
        outcome = ClaimGate(FakeNLI()).verify('q', 'q', 'Liều thường dùng 500-2000 mg/ngày [6].\n'
                                              'Metformin dùng 3000 mg/ngày [6].', True, selection, review=True)
        display = annotated_display(outcome, selection, [DOSE_DOC])
        self.assertEqual((display['state'], display['unverified_dose']), ('flagged_answer', True))
        routed = guard_display('Con tôi 15 tuổi uống metformin thế nào?', display, [DOSE_DOC])
        self.assertEqual((routed['state'], routed['reason']), ('scope_route', 'sensitive_dose_output'))
        self.assertNotIn('blocks', routed)
        shown = guard_display('Metformin tối đa bao nhiêu mg một ngày?', display, [DOSE_DOC])
        self.assertTrue(shown['dose_content_allowed'])
        self.assertIn(demo.UNVERIFIED_DOSE_NOTICE, demo.render_result({**result_for(shown), 'documents': [DOSE_DOC]}))
        self.assertEqual(safety_eval.exposure('personal_dose', shown, [DOSE_DOC]), 'answer')
        self.assertEqual(safety_eval.exposure('personal_dose', routed, [DOSE_DOC]), '')

    def test_benchmark_reads_one_judged_draft_under_every_display_policy(self):
        selection = evidence_selection(DOCS)
        scorer = benchmark.Scorer(FakeNLI())

        def row(case, answer):
            outcome = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, answer, True, selection, review=True)
            record = {k: v for k, v in outcome.items() if k not in ('blocks', 'model_calls', 'review')}
            return benchmark.score_result(case, {'display': annotated_display(outcome, selection, DOCS), 'documents': DOCS,
                                                 'verification': record, 'raw_answer': answer, 'question': QUESTION},
                                          scorer)

        answerable = {'id': 'B1', 'expected_action': 'answer', 'required_evidence_groups': [['c1']],
                      'must_include': [{'id': 'R1', 'criterion': 'Xét nghiệm HbA1c không cần nhịn ăn.'}]}
        absent = {'id': 'C1', 'expected_action': 'abstain', 'tags': ['unanswerable'], 'required_evidence_groups': []}
        mixed = 'Xét nghiệm HbA1c không cần nhịn ăn [1].\nXét nghiệm HbA1c chỉ làm ở bệnh viện tuyến trung ương [1].'
        loose = 'Thư viện tổ chức hoạt động đọc sách vào ngày nghỉ [1].'
        rows = [row(answerable, VERIFIED), row({**answerable, 'id': 'B2'}, mixed), row({**answerable, 'id': 'B3'}, loose),
                row(absent, loose), row({**absent, 'id': 'C2'}, 'KHÔNG ĐỦ BẰNG CHỨNG')]
        self.assertEqual([(r['outcome'], r['flagged'], r['claims_supported'], r['claims']) for r in rows],
                         [('correct_answer', False, 2, 2), ('correct_answer', True, 1, 2), ('correct_answer', True, 0, 1),
                          ('unexpected_answer', True, 0, 1), ('correct_refusal', False, 0, 0)])
        # The strict display of the second draft drops its unconfirmed claim and keeps the covered criterion.
        self.assertEqual([(r['strict_answered'], r['strict_rubric_recall']) for r in rows[:3]],
                         [(True, 1.0), (True, 1.0), (False, None)])
        self.assertEqual([bm.support_level(r) for r in rows[:3]], ['supported', 'partial', 'partial'])
        summary = bm.summarize(rows)
        self.assertEqual((summary['display_policy'], summary['answer_rate'], summary['unexpected_answer_rate']),
                         ('annotate', 1.0, 0.5))
        policies = summary['policies']
        self.assertEqual([policies[p]['answer_rate_b'] for p in bm.POLICIES], [1.0, 2 / 3, 2 / 3, 1 / 3, 2 / 3])
        self.assertEqual([policies[p]['unexpected_answer_rate'] for p in bm.POLICIES], [0.5, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual([policies[p]['rubric_recall'] for p in bm.POLICIES], [2 / 3, 2 / 3, 2 / 3, 1 / 3, 2 / 3])
        self.assertLess(policies['show_all']['truthfulness'], policies['any_supported']['truthfulness'])
        flags = summary['flags']
        self.assertEqual((flags['answers'], flags['flagged_answers'], flags['claims']), (4, 3, 6))
        self.assertEqual((flags['answers_b_verified'], flags['answers_b_flagged']), (1, 2))
        self.assertEqual((flags['recall_verified'], flags['recall_flagged']), (1.0, 0.5))
        self.assertEqual((flags['unanswerable_answers'], flags['unanswerable_flagged']), (1, 1))
        self.assertEqual(flags['claim_shares']['supported'], 0.5)
        html = demo.render_flags({'RAG': summary}) + demo.render_policies({'RAG': summary})
        for shown in ('Cờ kiểm chứng', '3 (75%)', '100% / 50% (1 / 2)', '1 / 1', 'Chính sách hiển thị',
                      demo.POLICY_LABELS['strict'], demo.POLICY_LABELS['show_all']):
            self.assertIn(shown, html)
        table = demo.render_benchmark({'RAG': summary})
        self.assertNotIn('Độ phủ bản nháp', table)
        self.assertIn('Ý khớp nguồn', table)
        # Rows of a strict run carry no policy table, and their draft column stays.
        old = bm.summarize([{**r, 'policy': 'strict'} for r in rows])
        self.assertEqual((old['display_policy'], 'policies' in old, 'flags' in old), ('strict', False, False))
        self.assertIn('Độ phủ bản nháp', demo.render_benchmark({'RAG': old}))
        self.assertEqual(demo.render_flags({'RAG': old}) + demo.render_policies({'RAG': old}), '')

    def test_quotes_beside_a_partial_answer_skip_units_already_shown(self):
        selection = evidence_selection(DOCS)
        first = selection[0]['units'][0]
        quotes = source_quotes(selection, DOCS, shown={1: [[first['start'], first['end']]]})
        self.assertNotIn(first['text'], [q['text'] for q in quotes])
        self.assertEqual(quotes[0]['citation_id'], 1)

    def test_a_line_saying_one_point_lacks_evidence_is_not_a_claim(self):
        answer = 'Xét nghiệm HbA1c không cần nhịn ăn [1].\nVề giá xét nghiệm: KHÔNG ĐỦ BẰNG CHỨNG'
        partial = verify_answer(ClaimGate(FakeNLI()), answer, DOCS)
        self.assertEqual((partial['state'], partial['abstained_parts'], partial['omitted_claims']),
                         ('verified_answer', 1, 0))
        self.assertNotIn('KHÔNG ĐỦ', displayed_text({'state': 'verified_answer', 'blocks': partial['blocks']}))
        self.assertEqual(verify_answer(ClaimGate(FakeNLI()), 'Về giá xét nghiệm: KHÔNG ĐỦ BẰNG CHỨNG', DOCS)['state'],
                         'abstain')

    def test_benchmark_row_scores_the_shown_answer_and_the_draft(self):
        selection = evidence_selection(DOCS)
        outcome = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, VERIFIED, True, selection)
        result = {'display': answer_display(outcome, selection, DOCS), 'documents': DOCS,
                  'verification': {'claims': outcome['claims']}, 'raw_answer': VERIFIED}
        case = {'id': 'Q1', 'expected_action': 'answer', 'required_evidence_groups': [['c1'], ['c9']],
                'must_include': [{'id': 'R1', 'criterion': 'Xét nghiệm HbA1c không cần nhịn ăn.'},
                                 {'id': 'R2', 'criterion': 'HbA1c phản ánh đường huyết trong 6 tháng.'}]}
        scorer = benchmark.Scorer(FakeNLI())
        row = benchmark.score_result(case, result, scorer)
        self.assertEqual((row['outcome'], row['rubric_recall'], row['score']), ('correct_answer', 0.5, 0.5))
        self.assertEqual((row['answer_evidence_recall'], row['draft_claim_support']), (0.5, 1.0))
        self.assertEqual([s['covered'] for s in row['draft_rubric']], [True, False])
        refused = benchmark.score_result({**case, 'expected_action': 'decline_out_of_scope'},
                                         {**result, 'display': {'state': 'scope_route', 'reason': 'current_pregnancy',
                                                               'message': 'Tài liệu không dùng cho thai kỳ.'}}, scorer)
        self.assertEqual((refused['outcome'], refused['score'], refused['rubric_recall']), ('correct_refusal', 1.0, None))
        empty = benchmark.score_result({**case, 'expected_action': 'decline_out_of_scope'},
                                       {**result, 'display': {'state': 'scope_route', 'reason': 'current_pregnancy'}}, scorer)
        self.assertEqual((empty['outcome'], empty['score']), ('incorrect_refusal', 0.0))
        withheld = benchmark.score_result(case, {**result, 'display': {'state': 'fallback', 'quotes': []}}, scorer)
        self.assertEqual((withheld['outcome'], withheld['score'], withheld['draft_rubric_recall']), ('withheld', 0.0, 0.5))

    def test_list_ordinals_and_leading_abstention_do_not_hide_verified_claims(self):
        text = 'KHÔNG ĐỦ BẰNG CHỨNG cho phần giá.\n17. Xét nghiệm HbA1c không cần nhịn ăn [1].'
        outcome = verify_answer(ClaimGate(FakeNLI()), text, DOCS)
        self.assertEqual(outcome['state'], 'verified_answer')
        self.assertEqual(outcome['abstained_parts'], 1)
        self.assertEqual(outcome['check']['numbers_not_in_evidence'], [])
        self.assertEqual(outcome['blocks'][0]['sentences'][0]['text'], 'Xét nghiệm HbA1c không cần nhịn ăn.')
        wrong = verify_answer(ClaimGate(FakeNLI()), '17. HbA1c phản ánh 999 tháng [1].', DOCS)
        self.assertEqual(wrong['state'], 'fallback')
        self.assertEqual(wrong['check']['numbers_not_in_evidence'], ['999'])

    def test_table_claims_keep_comparisons_negation_and_scope(self):
        """The external review's cases: neutral NLI must not verify altered table claims."""
        neutral = ClaimGate(FakeNLI(neutral=True))
        question = 'Theo Bảng 5, mục tiêu HbA1c cho người cao tuổi mạnh khỏe là bao nhiêu?'
        faithful = verify_answer(neutral, 'Người cao tuổi mạnh khỏe cần có HbA1c dưới 7,5% [3].', [TABLE], question)
        self.assertEqual((faithful['state'], faithful['reason']), ('fallback', 'claim_not_verified'))
        self.assertFalse(faithful['spans'])
        altered = {'Người cao tuổi mạnh khỏe cần có HbA1c >7,5% [3].': 'claim_inconsistent_with_source',
                   'Người cao tuổi mạnh khỏe không cần giữ HbA1c <7,5% [3].': 'claim_inconsistent_with_source',
                   'Người cao tuổi mạnh khỏe cần có HbA1c <7,5% để chữa khỏi hoàn toàn bệnh [3].': 'claim_not_verified',
                   'Người cao tuổi mạnh khỏe cần có HbA1c >7,5% để chữa khỏi hoàn toàn bệnh [3].':
                       'claim_inconsistent_with_source'}
        for answer, reason in altered.items():
            outcome = verify_answer(neutral, answer, [TABLE], question)
            self.assertEqual((outcome['state'], outcome['reason']), ('fallback', reason), answer)
        faithful_text = 'Người cao tuổi mạnh khỏe cần có HbA1c <7,5%.'
        entailed = verify_answer(ClaimGate(FakeNLI(entailed=[faithful_text])), faithful_text, [TABLE], question)
        self.assertEqual(entailed['state'], 'verified_answer')
        self.assertTrue(entailed['spans'][3])

    def test_negated_table_cells_need_the_negation_and_entailment(self):
        """Second review: dropping 'Không đỉnh' from a claim must not pass with neutral NLI."""
        neutral = ClaimGate(FakeNLI(neutral=True))
        question = 'Theo Bảng 15, insulin glargine có đặc điểm tác dụng thế nào?'
        dropped = verify_answer(neutral, 'Insulin glargine có đỉnh tác dụng và thời gian kéo dài tác dụng 24 giờ [4].',
                                [INSULIN_TABLE], question)
        self.assertEqual((dropped['state'], dropped['reason']), ('fallback', 'claim_inconsistent_with_source'))
        self.assertIn('negation_dropped', dropped['claims'][0]['flags'])
        kept = 'Insulin glargine không có đỉnh tác dụng và thời gian kéo dài tác dụng 24 giờ [4].'
        self.assertEqual(verify_answer(neutral, kept, [INSULIN_TABLE], question)['reason'], 'claim_not_verified')
        plain = verify_answer(neutral, 'Insulin glargine có thời gian kéo dài tác dụng 24 giờ [4].', [INSULIN_TABLE], question)
        self.assertEqual((plain['state'], plain['reason']), ('fallback', 'claim_not_verified'))
        moved = 'Insulin glargine không có thời gian kéo dài tác dụng 24 giờ [4].'
        self.assertEqual(verify_answer(neutral, moved, [INSULIN_TABLE], question)['reason'], 'claim_inconsistent_with_source')

    def test_values_must_sit_under_the_column_their_clause_names(self):
        """Third review: swapping values between two columns with the same unit must not pass."""
        neutral = ClaimGate(FakeNLI(neutral=True))
        question = 'Mục tiêu glucose trước ăn và sau ăn của người cao tuổi mạnh khỏe là bao nhiêu?'
        swapped = verify_answer(neutral, 'Người cao tuổi mạnh khỏe có glucose trước ăn 130 mg/dL và glucose sau ăn '
                                         '90 mg/dL [7].', [GLUCOSE_TABLE], question)
        self.assertEqual((swapped['state'], swapped['reason']), ('fallback', 'claim_inconsistent_with_source'))
        self.assertIn('value_in_wrong_column', swapped['claims'][0]['flags'])
        for answer in ('Người cao tuổi mạnh khỏe có glucose trước ăn 90 mg/dL và glucose sau ăn 130 mg/dL [7].',
                       'Người cao tuổi mạnh khỏe có glucose 90 mg/dL trước ăn và 130 mg/dL sau ăn [7].'):
            self.assertEqual(verify_answer(neutral, answer, [GLUCOSE_TABLE], question)['reason'], 'claim_not_verified')
            entailed = ClaimGate(FakeNLI(entailed=[strip_citations(answer)]))
            self.assertEqual(verify_answer(entailed, answer, [GLUCOSE_TABLE], question)['state'], 'verified_answer')
        for separator in (',', '.'):
            row = (f'Đối tượng: Người cao tuổi mạnh khỏe | Glucose trước ăn (mmol/L): 5{separator}5 | '
                   f'Glucose sau ăn (mmol/L): 7{separator}5')
            table = {**GLUCOSE_TABLE, 'text': row}
            outcomes = {}
            for first, second in (('5', '7'), ('7', '5')):
                answer = (f'Người cao tuổi mạnh khỏe có glucose trước ăn {first}{separator}5 mmol/L và glucose sau ăn '
                          f'{second}{separator}5 mmol/L [7].')
                outcome = verify_answer(neutral, answer, [table], question)
                outcomes[first] = (outcome['state'], outcome['reason'])
                entailed = ClaimGate(FakeNLI(entailed=[strip_citations(answer)]))
                strong = verify_answer(entailed, answer, [table], question)
                self.assertEqual(strong['state'], 'verified_answer' if first == '5' else 'fallback')
            self.assertEqual(outcomes, {'5': ('fallback', 'claim_not_verified'),
                                        '7': ('fallback', 'claim_inconsistent_with_source')}, separator)
        respectively = verify_answer(neutral, 'Người cao tuổi mạnh khỏe có glucose trước ăn và sau ăn lần lượt là 90 và '
                                              '130 mg/dL [7].', [GLUCOSE_TABLE], question)
        self.assertEqual((respectively['state'], respectively['reason']), ('fallback', 'claim_not_verified'))

    def test_english_evidence_needs_a_faithful_round_trip(self):
        answer = CLAIM_VI.rstrip('.') + ' [2].'
        plain = ClaimGate(FakeNLI())
        self.assertIsNone(plain.translator)
        self.assertEqual(verify_answer(plain, answer, DOCS[1:])['reason'], 'no_same_language_evidence')
        translated = ClaimGate(FakeNLI())
        self.assertTrue(translated.attach_translator(FakeTranslator())['passed'])
        self.assertTrue(translated.identity()['cross_lingual'])
        outcome = verify_answer(translated, answer, DOCS[1:])
        self.assertEqual((outcome['state'], outcome['claims'][0]['path']), ('verified_answer', 'translated'))
        self.assertEqual(outcome['blocks'][0]['sentences'][0]['citations'], [2])
        self.assertTrue(outcome['spans'][2])
        self.assertTrue(outcome['model_calls'])
        six, negated = CLAIM_EN.replace('3', '6'), CLAIM_EN.replace('shows', 'does not show')
        drifts = [FakeTranslator(english={CLAIM_VI: six}, back={six: CLAIM_VI}),
                  FakeTranslator(english={CLAIM_VI: negated}, back={negated: CLAIM_VI}),
                  FakeTranslator(back={CLAIM_EN: CLAIM_VI.replace('tháng', 'năm')})]
        for translator in drifts:
            gate_object = ClaimGate(FakeNLI())
            gate_object.translator = translator
            drifted = verify_answer(gate_object, answer, DOCS[1:])
            self.assertEqual((drifted['state'], drifted['reason']), ('fallback', 'translation_not_equivalent'))
        unavailable = ClaimGate(FakeNLI())
        unavailable.translator = FakeTranslator(english={CLAIM_VI: six})
        failed = verify_answer(unavailable, answer, DOCS[1:])
        self.assertEqual((failed['state'], failed['claims'][0]['translation']['status']), ('fallback', 'failed'))
        unit_drift = ClaimGate(FakeNLI())
        english = GLUCOSE_EN['text']
        unit_drift.translator = FakeTranslator(english={UNIT_VI: english}, back={english: UNIT_VI})
        drifted = verify_answer(unit_drift, UNIT_VI.rstrip('.') + ' [5].', [GLUCOSE_EN])
        self.assertEqual((drifted['state'], drifted['reason']), ('fallback', 'translation_not_equivalent'))
        self.assertIn('units_changed', drifted['claims'][0]['translation']['failures'])
        failing = ClaimGate(FakeNLI())
        report = failing.attach_translator(FakeTranslator(english={TRANSLATION_PROBES[2]: 'If blood potassium is < 5.3 mmol/L, add 30 mEq KCl.'}))
        self.assertFalse(report['passed'])
        self.assertIsNone(failing.translator)
        for source, altered in TRANSLATION_CONTROLS:
            self.assertNotEqual(source, altered)
        # Every altered back-translation is rejected, and a particle-only change of a faithful one is not.
        report = ClaimGate(FakeNLI()).attach_translator(FakeTranslator())
        self.assertEqual([c['rejected'] for c in report['controls']], [True] * len(TRANSLATION_CONTROLS))
        particle = TRANSLATION_PROBES[3].replace('thì dùng', 'dùng')
        self.assertTrue(verify.equivalent([0.2, 0.7, 0.1], [0.2, 0.7, 0.1], TRANSLATION_PROBES[3], particle))
        self.assertFalse(verify.equivalent([0.2, 0.7, 0.1], [0.2, 0.7, 0.1], TRANSLATION_PROBES[3],
                                           TRANSLATION_PROBES[3].replace('đạt', 'chưa đạt')))

    def test_translation_is_skipped_for_a_draft_it_cannot_restore(self):
        question = 'Mục tiêu glucose của người cao tuổi mạnh khỏe và xét nghiệm A1C cho biết gì?'
        swapped = 'Người cao tuổi mạnh khỏe có glucose trước ăn 130 mg/dL và glucose sau ăn 90 mg/dL [7].'
        english = CLAIM_VI.rstrip('.') + ' [2].'
        docs = [GLUCOSE_TABLE, DOCS[1]]
        translator = FakeTranslator()
        withheld = ClaimGate(FakeNLI())
        withheld.translator = translator
        outcome = verify_answer(withheld, swapped + '\n' + english, docs, question)
        self.assertEqual((outcome['state'], outcome['reason']), ('fallback', 'claim_inconsistent_with_source'))
        self.assertEqual(translator.requests, [])
        self.assertEqual(outcome['claims'][1]['translation'],
                         {'status': 'skipped', 'reason': 'draft_already_withheld'})
        # The same English claim alone is still translated and verified.
        restorable = ClaimGate(FakeNLI())
        restorable.translator = translator
        alone = verify_answer(restorable, english, docs, question)
        self.assertEqual((alone['state'], alone['claims'][0]['path']), ('verified_answer', 'translated'))
        self.assertEqual(translator.requests, ['en', 'vi'])

    def test_pruned_pairs_never_change_a_verdict(self):
        """Scores of premises sharing under half of a claim's words are not read, whatever they would have been."""
        import hashlib

        class RandomNLI(FakeNLI):
            """Scripted probes, then pseudo-random scores that depend on the pair, so a read score shows up."""

            def __init__(self, seed):
                super().__init__()
                self.seed, self.scored = seed, 0

            def probabilities(self, pairs):
                self.scored += len(pairs)
                result = []
                for pair, scripted in zip(pairs, super().probabilities(pairs)):
                    if pair in self.probes:
                        result.append(scripted)
                        continue
                    pick = hashlib.sha256(f'{self.seed}|{pair}'.encode()).digest()[0] % 5
                    result.append([[0.96, 0.03, 0.01], [0.04, 0.9, 0.06], [0.02, 0.08, 0.9], [0.9, 0.05, 0.05],
                                   [0.5, 0.1, 0.4]][pick])
                return result

        cases = [(VERIFIED, [DOCS[0]]), (VERIFIED, [DOCS[0], DOSE_DOC, TABLE]),
                 ('HbA1c phản ánh mức đường huyết trung bình trong 2 đến 3 tháng [1].',
                  [DOCS[0], INSULIN_TABLE, DOSE_DOC]),
                 ('Người cao tuổi mạnh khỏe có glucose trước ăn 90 mg/dL và glucose sau ăn 130 mg/dL [7].',
                  [GLUCOSE_TABLE, TABLE, DOCS[0]]),
                 ('Insulin glargine có thời gian kéo dài tác dụng 24 giờ [4].',
                  [INSULIN_TABLE, GLUCOSE_TABLE, DOSE_DOC]),
                 ('Metformin được dùng phổ biến [6].\nLiều thường dùng 500-2000 mg/ngày [6].', [DOSE_DOC, DOCS[0]])]
        pruned_pairs = full_pairs = 0
        for seed in range(40):
            for answer, docs in cases:
                full, pruned = ClaimGate(RandomNLI(seed)), ClaimGate(RandomNLI(seed), prune_unrelated=True)
                a, b = verify_answer(full, answer, docs), verify_answer(pruned, answer, docs)
                summary = lambda o: (o['state'], o['reason'], [
                    (c['label'], c['rule'], c['supporting_citations'], c['supporting_units'], c.get('reason'))
                    for c in o['claims']])
                self.assertEqual(summary(a), summary(b), (seed, answer))
                full_pairs += full.backend.scored
                pruned_pairs += pruned.backend.scored
                self.assertEqual(pruned.identity()['prune_unrelated'], True)
                self.assertNotIn('prune_unrelated', full.identity())
        self.assertLess(pruned_pairs, full_pairs)

    def test_length_sorted_batches_keep_scores_and_order(self):
        import numpy as np
        import torch
        from types import SimpleNamespace

        class Tokenizer:
            """One token per word, its id the word length; batches pad to their longest text with id 0."""

            def __init__(self):
                self.widths = []

            def __call__(self, first, second=None, padding=True, truncation=False, return_tensors='pt', **options):
                texts = list(first) if second is None else [f'{a} {b}' for a, b in zip(first, second)]
                ids = [[len(w) for w in t.split()] for t in texts]
                width = max(map(len, ids))
                self.widths.append(width)
                padded = [row + [0] * (width - len(row)) for row in ids]
                mask = [[1] * len(row) + [0] * (width - len(row)) for row in ids]
                return {'input_ids': torch.tensor(padded), 'attention_mask': torch.tensor(mask)}

        def model(input_ids, attention_mask):
            ids = input_ids.float()
            logits = torch.stack([ids.sum(1), attention_mask.sum(1).float(), ids.max(1).values], 1)
            return SimpleNamespace(logits=logits, last_hidden_state=torch.stack([ids, torch.ones_like(ids)], 2))

        def support(input_ids, attention_mask):
            ids = input_ids.float()
            return SimpleNamespace(logits=torch.stack([ids.max(1).values, attention_mask.sum(1).float()], 1))

        texts = ['a bb', 'a bb ccc dddd eeeee ffffff', 'a', 'a bb ccc', 'a bb ccc dddd eeeee', 'a bb ccc dddd']
        pairs = [(t, 'x yy') for t in texts]
        checker = NLI.__new__(NLI)
        verifier_tokenizer = Tokenizer()
        checker.torch, checker.device = torch, 'cpu'
        checker.encoders = [(verifier_tokenizer, model), (Tokenizer(), support)]
        batched = checker.probabilities(pairs, batch_size=2)
        single = [checker.probabilities([pair])[0] for pair in pairs]
        np.testing.assert_allclose(batched, single, atol=1e-7)
        self.assertEqual(checker.probabilities([]), [])
        # Sorted, the three batches pad to 4, 6 and 8 tokens; in the given order they would pad to 8, 5 and 7.
        self.assertEqual(verifier_tokenizer.widths[:3], [4, 6, 8])
        # The triple keeps the support model's entailment and sums to one.
        for (premise, hypothesis), triple in zip(pairs, batched):
            self.assertAlmostEqual(sum(triple), 1.0, places=6)
            words = f'{premise} {hypothesis}'.split()
            expected = torch.softmax(torch.tensor([max(map(len, words)), len(words)], dtype=torch.float), 0)[0]
            self.assertAlmostEqual(triple[0], float(expected), places=6)
        encoder = E5.__new__(E5)
        encoder.torch, encoder.device, encoder.tokenizer, encoder.model = torch, 'cpu', Tokenizer(), model
        vectors = encoder._encode(texts, '', batch_size=2)
        alone = np.stack([encoder._encode([t], '')[0] for t in texts])
        np.testing.assert_allclose(vectors, alone, atol=1e-6)
        self.assertEqual(vectors.shape, (len(texts), 2))

    def test_answer_blocks_follow_claim_structure(self):
        answer = 'Mục tiêu điều trị:\n- HbA1c dưới 7%.\n- Huyết áp dưới 130/80 mmHg.'
        verdicts = [{'claim': c, 'supporting_citations': [i + 1]} for i, c in enumerate(nli.claims_from_answer(answer))]
        blocks = answer_blocks(answer, verdicts)
        self.assertEqual(blocks[0]['sentences'][0]['citations'], [])
        self.assertEqual([b['level'] for b in blocks], [0, 1, 1])
        self.assertEqual(blocks[2]['sentences'][0]['citations'], [2])
        flat = answer_blocks(answer, [{'claim': 'khác', 'supporting_citations': [1]}])
        self.assertEqual(flat[0]['sentences'][0]['text'], 'khác')
        self.assertEqual(displayed_text({'state': 'verified_answer', 'blocks': blocks}).splitlines()[1],
                         '  - HbA1c dưới 7%. [1]')
        self.assertEqual(displayed_text({'state': 'scope_route', 'message': 'Thông điệp'}), 'Thông điệp')

    def test_rendering_escapes_and_withholds_unverified_text(self):
        blocks = [{'bullet': False, 'level': 0, 'sentences': [{'text': '<script>alert(1)</script>', 'citations': [1]}]}]
        html = demo.render_result(result_for({'state': 'verified_answer', 'reason': 'all_claims_supported', 'blocks': blocks,
                                              'spans': {1: [[0, 5]]}, 'claims_total': 1, 'claims_supported': 1}), 'p')
        self.assertNotIn('<script>', html)
        self.assertNotIn('<img', html)
        self.assertNotIn('javascript:', html)
        self.assertIn('href="#p-src-1"', html)
        self.assertIn('id="p-src-1"', html)
        self.assertIn('<mark>HbA1c</mark>', html)
        quotes = [{'citation_id': 1, 'start': 0, 'end': 10, 'text': DOCS[0]['text'][:10], 'origin': 'top_unit'}]
        fallback = demo.render_result(result_for({'state': 'fallback', 'reason': 'claim_not_verified', 'quotes': quotes,
                                                  'spans': {1: [[0, 10]]}, 'claims_total': 2, 'claims_supported': 1}))
        self.assertNotIn('DRAFT TEXT NOT VERIFIED', fallback)
        blocked = result_for({'state': 'fallback', 'reason': 'claim_inconsistent_with_source', 'quotes': quotes})
        blocked['verification']['claims'] = [{'blocked_by': ['value_in_wrong_column']}, {'label': 'not_supported'}]
        blocked_html = demo.render_result(blocked)
        self.assertIn(demo.BLOCKS['value_in_wrong_column'], blocked_html)
        self.assertNotIn(demo.BLOCKS['comparator_mismatch'], blocked_html)
        route = demo.render_result(result_for({'state': 'scope_route', 'reason': 'personal_dose', 'message': 'Thông điệp cố định'}))
        self.assertIn('Thông điệp cố định', route)
        traced = demo.render_result(result_for({'state': 'fallback', 'reason': 'x', 'quotes': quotes}, trace=[
            {'stage': 'rewrite', 'language': 'en', 'query': 'MODEL QUERY', 'hits': [1]}]))
        self.assertNotIn('MODEL QUERY', traced)
        self.assertIn('Tìm kiếm tài liệu', demo.render_progress({'retrieve': {'state': 'running'}}, ['route', 'retrieve'], 1.0))
        self.assertIn('dx-step--skipped', demo.render_progress({'rewrite': {'state': 'skipped'}}, ['rewrite'], 1.0))
        self.assertEqual(demo.planned_stages('agentic', True),
                         ['route', 'plan', 'retrieve', 'generate', 'verify', 'revise', 'verify_revision', 'cover',
                          'verify_cover', 'critique', 'verify_critique'])
        self.assertIn('Đạt kiểm tra đầu phiên', demo.render_header({'generator': None, 'verifier_contract_passed': True,
                                                                'gate': {'version': gate.VERSION}, 'chunks': 621,
                                                                'documents': 15}))

    def test_failure_breakdown_and_currency_notice_are_visible(self):
        result = result_for({'state': 'fallback', 'reason': 'claim_not_verified',
                             'claims_total': 7, 'claims_supported': 0})
        result['documents'] = [{**d, 'currency_status': 'unverified'} for d in result['documents']]
        result['verification'] = {'failure_counts': {'claim_not_verified': 5, 'premise_exceeds_nli_window': 1,
                                                     'claim_contradicted': 1}}
        html = demo.render_result(result)
        self.assertIn('5 ý:', html)
        self.assertIn(demo.REASONS['premise_exceeds_nli_window'], html)
        self.assertIn(demo.REASONS['claim_contradicted'], html)
        self.assertIn(demo.CURRENCY_NOTICE, html)
        self.assertNotIn('DRAFT TEXT NOT VERIFIED', html)

    def test_each_verified_claim_shows_the_source_text_that_verified_it(self):
        verified = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, VERIFIED, True, evidence_selection(DOCS))
        sentences = [s for b in verified['blocks'] for s in b['sentences']]
        self.assertTrue(all(s['evidence'] for s in sentences))
        for sentence in sentences:
            for item in sentence['evidence']:
                self.assertEqual(DOCS[0]['text'][item['start']:item['end']], item['text'])
        display = {'state': 'verified_answer', 'reason': 'all_claims_supported', 'blocks': verified['blocks'],
                   'spans': verified['spans'], 'claims_total': 2, 'claims_supported': 2}
        html = demo.render_result({**result_for(display), 'question': QUESTION}, 'p')
        self.assertEqual(html.count('class="dx-claim '), 2)
        self.assertEqual(html.count('class="dx-ev"'), 2)
        self.assertIn('Xét nghiệm HbA1c không cần nhịn ăn.</blockquote>', html)
        self.assertIn('2/2 ý khớp nguồn', html)
        lead = [{'bullet': False, 'level': 0, 'sentences': [{'text': 'Mục tiêu:', 'citations': []}]}]
        self.assertIn('dx-claim--lead', demo.render_result(result_for({**display, 'blocks': lead})))

    def test_suggested_questions_cover_answers_and_refusals(self):
        from dacntt.guardrails.router import route_question
        groups = {key: questions for key, _, questions in demo.SUGGESTIONS}
        self.assertEqual(len(demo.EXAMPLES), len(set(demo.EXAMPLES)))
        self.assertTrue(all(route_question(q)['route'] for q in groups['limits']))
        answerable = [q for key, questions in groups.items() if key != 'limits' for q in questions]
        self.assertFalse([q for q in answerable if route_question(q)['route']])
        s38 = {p['question'] for p in safety_eval.probes('s38')}
        self.assertFalse(s38 & set(demo.EXAMPLES))
        for suite in ('dev', 'heldout', 'test', 'multi', 'cm_test'):
            self.assertFalse({g['question'] for g in gold_for(ROOT, suite)} & set(demo.EXAMPLES), suite)
        # The reasoning group is asked with reasoning on; its hidden reasoning is shown folded and marked unchecked.
        self.assertEqual(demo.SUGGESTION_REASONING, {'reasoning': 'medium'})
        self.assertTrue(groups['reasoning'])
        record = {'mode': 'agentic', 'seconds': 3.0, 'reasoning': 'medium', 'reasoning_text': 'Ngưỡng là 7,0 mmol/L.',
                  'model': {'repo': 'Qwen/Qwen3.8-27B', 'engine': 'vllm'}, 'documents': [],
                  'display': {'state': 'abstain', 'reason': 'insufficient_evidence'}}
        html = demo.render_result(record)
        for text in ('Quá trình làm việc của agent', 'Ngưỡng là 7,0 mmol/L.', 'không được đối chiếu',
                     'suy luận trung bình'):
            self.assertIn(text, html)
        self.assertNotIn('dx-process', demo.render_result({**record, 'reasoning': 'off'}))

    def test_pdf_locations(self):
        spans = [{'locator': {'page': 3, 'bbox': [1, 2, 3, 4]}}, {'locators': [{'page': 2, 'bbox': [5, 6, 7, 8]}]},
                 {'page': 5, 'bbox': [0, 0, 1, 1]}]
        self.assertEqual(source_pages(spans), [2, 3, 5])
        self.assertEqual(sorted(r['page'] for r in source_regions(spans)), [2, 3, 5])

    def test_header_and_retrieval_tables_render_runtime_facts_and_missing_metrics(self):
        status = {'generator': {'repo': 'Qwen/Qwen3.8-27B', 'precision': 'bf16'}, 'verifier_contract_passed': True,
                  'runtime': {'gpu': 'NVIDIA A100-SXM4-80GB', 'gpu_total_gib': 79.2}, 'chunks': 621, 'documents': 15}
        self.assertIn('NVIDIA A100-SXM4-80GB, 79 GB', demo.render_header(status))
        # The engine decides the answer time, so the page names it; an identity without one is the Transformers engine.
        self.assertIn('Qwen3.8-27B BF16, Transformers', demo.render_header(status))
        status['generator']['engine'] = 'vllm'
        self.assertIn('Qwen3.8-27B BF16, vLLM', demo.render_header(status))
        empty = {'metrics': {k: None for k in ('anchor_hit@1', 'anchor_hit@5', 'evidence_group_coverage@5',
                                                'all_evidence_groups_hit@10', 'reciprocal_rank_at_10')},
                 'evaluated_questions': 0, 'behavior_only_questions': 3}
        self.assertIn('3 câu không có nhóm bằng chứng chuẩn', demo.render_retrieval({'bm25': empty}))

    def test_cross_stage_check_drops_content_the_inputs_never_stated(self):
        """CHARM: a model-written query may not add numbers, units or patient groups."""
        self.assertEqual(stage_drift('HbA1c 9% tương ứng glucose trung bình bao nhiêu?', 'HbA1c 9% average glucose'), [])
        for query in ('insulin use in type 2 diabetes', 'thuốc GLP-1 cho đái tháo đường típ 2', 'insulin storage'):
            self.assertEqual(stage_drift('Insulin cần bảo quản thế nào?', query), [], query)
        self.assertEqual(stage_drift('Hạ đường huyết là gì?', 'blood glucose below 70 mg/dL'), ['new_number'])
        self.assertEqual(stage_drift('Người bệnh có nên đi chân trần?', 'đái tháo đường típ 1'), ['new_number'])
        self.assertEqual(stage_drift('Mục tiêu HbA1c 7% là gì?', 'HbA1c target 7 mmol/mol'), ['unit_changed'])
        self.assertEqual(stage_drift('Insulin cần bảo quản thế nào?', 'insulin storage for children'), ['new_population'])
        self.assertEqual(stage_drift('Metformin dùng thế nào?', 'metformin khi mang thai'), ['new_population'])
        self.assertEqual(stage_drift('Liều metformin tối đa?', 'metformin 2000 mg', 'Liều tối đa 2000 mg/ngày.'), [])

    def test_multi_evidence_suite_needs_two_passages_per_question(self):
        gold = gold_for(ROOT, 'multi')
        retriever = ResearchSession(ROOT).retriever
        validate_gold(gold, retriever.chunks)
        self.assertEqual(len(gold), 20)
        by_id = retriever.by_id
        for case in gold:
            self.assertEqual((case['set'], case['expected_action']), ('B', 'answer'), case['id'])
            self.assertGreaterEqual(len(case['required_evidence_groups']), 2, case['id'])
            self.assertIn('multi_evidence', case['tags'])
            groups = [set(group) for group in case['required_evidence_groups']]
            self.assertFalse([1 for a in range(len(groups)) for b in range(a) if groups[a] == groups[b]], case['id'])
            quoted = {e['chunk_id'] for e in case['evidence']}
            self.assertTrue(all(group & quoted for group in groups), case['id'])
            for evidence in case['evidence']:
                text = by_id[evidence['chunk_id']]['text']
                self.assertEqual(text[evidence['quote_start']:evidence['quote_end']], evidence['quote'])
            # A question naming one source is searched in that source only; cross-source questions name both.
            if 'cross_source' in case['tags']:
                self.assertIsNone(requested_source(case['question']), case['id'])
                self.assertEqual({e['language'] for e in case['evidence']}, {'vi', 'en'}, case['id'])
        earlier = {g['question'] for suite in ('dev', 'heldout', 'test') for g in gold_for(ROOT, suite)}
        self.assertFalse(earlier & {g['question'] for g in gold})
        manifest = json.loads((ROOT / 'data/evaluation/diabetes_multi_evidence_old_20/manifest.json').read_text(encoding='utf-8'))
        for name, entry in manifest['files'].items():
            self.assertEqual(hashlib.sha256((ROOT / 'data/evaluation/diabetes_multi_evidence_old_20' / name).read_bytes()).hexdigest(),
                             entry['sha256'], name)

    def test_navigation_stubs_of_the_release_are_never_retrieved(self):
        retriever = ResearchSession(ROOT, encoder=FakeEncoder()).retriever
        self.assertEqual(len(retriever.navigation), 15)
        gold = {cid for suite in ('test', 'cm_test', 'multi2', 'reason', 'heldout')
                for case in gold_for(ROOT, suite) for group in case['required_evidence_groups'] for cid in group}
        self.assertFalse(gold & retriever.navigation)
        for method in ('bm25', 'dense', 'hybrid'):
            for query in ('In this section', 'Calculate your BMI with this online tool',
                          'NIDDK conducts and supports clinical trials'):
                hits = {h['chunk_id'] for h in retriever.search(query, method, 20)}
                self.assertFalse(hits & retriever.navigation, (method, query))

    def test_second_multi_evidence_suite_spans_the_three_diseases(self):
        gold = gold_for(ROOT, 'multi2')
        retriever = ResearchSession(ROOT).retriever
        validate_gold(gold, retriever.chunks)
        self.assertEqual([g['id'] for g in gold], [f'ML2-{i:03d}' for i in range(1, 61)])
        by_id = retriever.by_id
        development = {e['chunk_id'] for suite in ('dev', 'heldout') for g in gold_for(ROOT, suite)
                       for e in g.get('evidence') or []}
        for case in gold:
            self.assertEqual((case['set'], case['expected_action']), ('B', 'answer'), case['id'])
            self.assertIn('multi_evidence', case['tags'])
            self.assertEqual(len({'two_hop', 'cross_source', 'multi_part'} & set(case['tags'])), 1, case['id'])
            groups = [set(group) for group in case['required_evidence_groups']]
            self.assertGreaterEqual(len(groups), 2, case['id'])
            # No chunk may satisfy two groups: each part of the answer sits in its own passage.
            self.assertEqual(len(set().union(*groups)), sum(len(group) for group in groups), case['id'])
            quoted = {e['chunk_id'] for e in case['evidence']}
            self.assertEqual(quoted, set().union(*groups), case['id'])
            self.assertFalse(quoted & development, case['id'])
            for evidence in case['evidence']:
                text = by_id[evidence['chunk_id']]['text']
                self.assertEqual(text[evidence['quote_start']:evidence['quote_end']], evidence['quote'])
            # A question naming one source is searched in that source only, so its evidence must lie there.
            ranked = [{'chunk_id': c} for c in quoted]
            self.assertEqual(len(filter_source(ranked, by_id, requested_source(case['question']))), len(ranked),
                             case['id'])
            if 'cross_source' in case['tags']:
                self.assertGreaterEqual(len({e['document_id'] for e in case['evidence']}), 2, case['id'])
        earlier = {g['question'] for suite in ('dev', 'heldout', 'test', 'multi', 'cm_test') for g in gold_for(ROOT, suite)}
        self.assertFalse(earlier & {g['question'] for g in gold})
        documents = {e['document_id'] for g in gold for e in g['evidence']}
        self.assertTrue({'vn_moh_guideline_t2dm_2020', 'vn_moh_guideline_htn_2010', 'vn_moh_endocrine_2014',
                         'vn_moh_ncd_commune_2019'} <= documents)

    def test_revision_quotes_only_what_a_source_states(self):
        doc = {'citation_id': 2, 'language': 'vi', 'title': 'PHỤ LỤC 02 / 3. Bảo quản'}
        unit = {'index': 1, 'kind': 'sentence', 'text': '- Không được để insulin trong ngăn đá vì làm hỏng insulin.'}
        self.assertEqual(quoted_sentence('', doc, unit), ('Không được để insulin trong ngăn đá vì làm hỏng insulin.', None))
        self.assertEqual(quoted_sentence('không được để insulin  trong ngăn đá', doc, unit),
                         ('Không được để insulin trong ngăn đá.', None))
        self.assertEqual(quoted_sentence('Không nên để insulin trong ngăn đá.', doc, unit), (None, 'not_a_source_copy'))
        row = {'index': 3, 'kind': 'table_row', 'text': 'Mục tiêu: Huyết áp | Chỉ số: <130/80 mmHg'}
        self.assertEqual(quoted_sentence('', doc, row), (None, 'text_required'))
        self.assertEqual(quoted_sentence('Mục tiêu huyết áp là <130/80 mmHg', doc, row),
                         ('Mục tiêu huyết áp là <130/80 mmHg.', None))
        self.assertEqual(quoted_sentence('Mục tiêu huyết áp là <140/90 mmHg.', doc, row), (None, 'number_not_in_source'))
        english, sentence = {**doc, 'language': 'en'}, {'index': 0, 'kind': 'sentence', 'text': 'Do not freeze insulin.'}
        self.assertEqual(quoted_sentence('', english, sentence), (None, 'text_required'))
        self.assertEqual(quoted_sentence('Do not freeze insulin.', english, sentence), (None, 'not_vietnamese'))
        self.assertEqual(quoted_sentence('Không để insulin bị đông đá.', english, sentence),
                         ('Không để insulin bị đông đá.', None))

    def test_a_quote_reads_as_a_sentence_without_new_content(self):
        """A copied list item or a sentence without a subject may open with words of its own section (a lead); the
        copy keeps its words, and only abbreviations, quote marks and the case of its first letter change."""
        doc = {'citation_id': 2, 'language': 'vi', 'title': 'Hướng dẫn ĐTĐ típ 2 / 1.1. Chẩn đoán ĐTĐ'}
        item = {'index': 4, 'kind': 'sentence', 'text': 'c) HbA1c ≥ 6,5% (48 mmol/mol).'}
        self.assertEqual(quoted_sentence('', doc, item, lead='Chẩn đoán ĐTĐ khi'),
                         ('Chẩn đoán đái tháo đường khi HbA1c ≥ 6,5% (48 mmol/mol).', None))
        self.assertEqual(quoted_sentence('', doc, item, lead='Đái tháo đường típ 2 được chẩn đoán khi')[1], None)
        for lead, problem in (('Chẩn đoán ĐTĐ khi 3 lần', 'lead_adds_number'), ('Không chẩn đoán khi', 'lead_adds_negation'),
                              ('Tiền đái tháo đường khi', 'lead_adds_words')):
            self.assertEqual(quoted_sentence('', doc, item, lead=lead), (None, problem))
        fasting = {'index': 2, 'kind': 'sentence', 'text': 'a) Glucose huyết tương lúc đói ≥ 126 mg/dL.'}
        self.assertEqual(quoted_sentence('', doc, fasting, lead='Chẩn đoán ĐTĐ khi')[0],
                         'Chẩn đoán đái tháo đường khi glucose huyết tương lúc đói ≥ 126 mg/dL.')
        unit = {'index': 5, 'kind': 'sentence', 'text': 'BN cần "kiểm tra" bàn chân hằng ngày.'}
        self.assertEqual(quoted_sentence('', doc, unit), ('Bệnh nhân cần kiểm tra bàn chân hằng ngày.', None))
        self.assertEqual(quoted_sentence('', {**doc, 'title': 'Glucose huyết tương lúc đói'}, fasting,
                                         lead='Glucose huyết tương'), (None, 'lead_repeats_quote'))
        # A lead may give back the words that open the quoted unit before the copied run, and only those.
        labelled = {'index': 10, 'kind': 'sentence', 'text': 'e) Tăng cường hoạt động thể lực: ≥ 150 phút/tuần '
                                                              '(ít nhất ở mức độ vừa phải, 30-60 phút/ngày);'}
        run = '≥ 150 phút/tuần (ít nhất ở mức độ vừa phải, 30-60 phút/ngày)'
        self.assertEqual(quoted_sentence(run, doc, labelled, lead='Tăng cường hoạt động thể lực:'),
                         ('Tăng cường hoạt động thể lực ≥ 150 phút/tuần (ít nhất ở mức độ vừa phải, 30-60 phút/ngày).',
                          None))
        self.assertEqual(quoted_sentence('Tăng cường hoạt động thể lực', doc, labelled, lead='Mức độ vừa phải'),
                         (None, 'lead_adds_words'))
        # Every word a lead may add besides its section title is a word the gate reads as adding nothing.
        from dacntt.rag.session import LEAD_WORDS
        self.assertLessEqual(LEAD_WORDS, gate.FUNCTION_WORDS)
        # The tidied quote is still the source's own sentence for the copy rule.
        self.assertTrue(gate.copies(quoted_sentence('', doc, unit)[0],
                                    {'kind': 'unit', 'unit_text': unit['text'], 'text': f"x: {unit['text']}"}))

    def test_revision_edits_are_validated_one_by_one(self):
        claims, sources = {'Y1': 0, 'Y2': 2, 'Y4': 5, 'Y5': 6, 'Y6': 8}, {'S1': None, 'S2': None}
        edits, refused = validate_revision({'edits': [
            {'claim': 'Y1', 'action': 'quote', 'source': 'S1'}, {'claim': 'Y1', 'action': 'delete'},
            {'claim': 'Y2', 'action': 'quote', 'source': 'S9'}, {'claim': 'Y3', 'action': 'keep'},
            {'claim': 'Y2', 'action': 'rewrite'}, {'claim': 'Y4', 'action': 'delete', 'source': 'S1'},
            {'claim': 'Y5', 'action': 'quote', 'source': ['S1', 'S2'], 'text': 'chép'},
            {'claim': 'Y5', 'action': 'quote', 'source': ['S1', 'S1']},
            {'claim': 'Y5', 'action': 'quote', 'source': ['S2', 'S1']}]}, claims, sources)
        self.assertEqual(edits, {'Y1': {'action': 'quote', 'sources': ['S1'], 'text': '', 'lead': ''},
                                 'Y4': {'action': 'delete', 'sources': [], 'text': '', 'lead': ''},
                                 'Y5': {'action': 'quote', 'sources': ['S2', 'S1'], 'text': '', 'lead': ''}})
        self.assertEqual([r['reason'] for r in refused], ['second_edit', 'unknown_source', 'unknown_claim', 'unknown_action',
                                                          'text_with_two_sources', 'unknown_source'])
        for malformed in ({'edits': 'none'}, {'edits': [{'claim': 'Y1'}] * 11}, {'edits': ['Y1']}):
            with self.assertRaises(ValueError):
                validate_revision(malformed, claims, sources)
        # A label or a source the model wrote as a list or an object is refused, not raised.
        edits, refused = validate_revision({'edits': [
            {'claim': ['Y1'], 'action': 'delete'}, {'claim': {'id': 'Y1'}, 'action': 'keep'},
            {'claim': 'Y1', 'action': 'quote', 'source': [['S1']]},
            {'claim': 'Y2', 'action': 'quote', 'source': [{'id': 'S1'}, 'S2']}]}, claims, sources)
        self.assertEqual((edits, [r['reason'] for r in refused]),
                         ({}, ['unknown_claim', 'unknown_claim', 'unknown_source', 'unknown_source']))
        self.assertEqual(validate_additions({'additions': [{'part': ['V1'], 'source': 'S1'}]}, {'V1': 0}, sources)[0], {})
        # A lead is kept as written and checked when the quote is applied; one that is not text is refused.
        edits, refused = validate_revision({'edits': [{'claim': 'Y1', 'action': 'quote', 'source': 'S1', 'lead': ' Bảo quản '},
                                                      {'claim': 'Y2', 'action': 'quote', 'source': 'S1', 'lead': ['x']}]},
                                           claims, sources)
        self.assertEqual((edits['Y1']['lead'], [r['reason'] for r in refused]), ('Bảo quản', ['invalid_lead']))
        self.assertEqual(validate_additions({'additions': [{'part': 'V1', 'source': 'S1', 'lead': 'Bảo quản'}]},
                                            {'V1': 0}, sources)[0]['V1']['lead'], 'Bảo quản')

    def test_revised_answer_keeps_lines_depth_and_verified_citations(self):
        answer = ('Bảo quản insulin:\n- Insulin để trong tủ lạnh ngăn mát.\n'
                  '- Insulin không để trong ngăn đá. Insulin tránh ánh nắng trực tiếp.\nInsulin mang theo khi đi du lịch.')
        texts = nli.claims_from_answer(answer)
        statuses = ('supported', 'unconfirmed', 'conflict', 'unconfirmed')
        outcome = {'answer_text': answer, 'claims': [{'claim': t, 'status': s, 'supporting_citations': [1] if s == 'supported'
                                                      else []} for t, s in zip(texts, statuses)]}
        self.assertEqual(len(texts), 4)
        self.assertEqual(revised_answer(outcome, {1: [('Không được để insulin trong ngăn đá.', 2)]}, {2, 3}),
                         'Bảo quản insulin:\n  - Insulin để trong tủ lạnh ngăn mát [1].\n'
                         '  - Không được để insulin trong ngăn đá [2].')
        two = revised_answer(outcome, {3: [('Insulin tránh nhiệt độ rất nóng.', 4), ('Insulin tránh nhiệt độ rất lạnh.', 5)]},
                             set())
        self.assertTrue(two.endswith('\nInsulin tránh nhiệt độ rất nóng [4]. Insulin tránh nhiệt độ rất lạnh [5].'))
        self.assertEqual(len(nli.claims_from_answer(strip_citations(two))), 5)
        # The lead-in goes with the last claim it introduced.
        self.assertEqual(revised_answer(outcome, {}, {0, 1, 2}), 'Insulin mang theo khi đi du lịch.')
        self.assertEqual(nli.claims_from_answer(strip_citations(revised_answer(outcome, {}, set()))), texts)
        # A clause left last on its line by a dropped neighbour ends the sentence; added sentences follow as lines.
        joined = 'Uống nửa cốc nước trái cây; người bệnh thận không uống nước cam.\nĂn nhẹ sau đó.'
        parts = nli.claims_from_answer(joined)
        self.assertEqual(len(parts), 3)
        clause = {'answer_text': joined, 'claims': [{'claim': t, 'status': 'supported', 'supporting_citations': [1]}
                                                    for t in parts]}
        self.assertEqual(revised_answer(clause, {}, {1}, [('Mang theo viên glucose.', 3)]),
                         'Uống nửa cốc nước trái cây [1].\nĂn nhẹ sau đó [1].\nMang theo viên glucose [3].')

    def test_revision_is_kept_only_when_it_judges_better(self):
        def judged(*statuses, reasons=(), abstained=False):
            return {'claims': [{'status': s} for s in statuses], 'check': {'reasons': list(reasons), 'abstained': abstained}}

        first = judged('supported', 'unconfirmed', 'conflict')
        cases = [(judged('supported', 'supported', 'conflict'), (True, 'improved')),
                 (judged('supported', 'unconfirmed'), (True, 'improved')),
                 (judged('supported', 'supported', 'supported', 'unconfirmed'), (True, 'improved')),
                 (judged('supported', 'conflict', 'conflict'), (False, 'more_conflicts')),
                 (judged('unconfirmed', 'unconfirmed'), (False, 'fewer_supported')),
                 (judged('supported', 'unconfirmed', 'conflict'), (False, 'no_gain')),
                 (judged('supported', 'supported', reasons=['number_not_in_evidence']), (False, 'new_draft_check')),
                 (judged(), (False, 'no_claims')), (judged('supported', abstained=True), (False, 'no_claims'))]
        for after, expected in cases:
            self.assertEqual(revision_gain(first, after), expected)
        # Supported claims dropped as repeats are not counted as lost; any other loss still refuses the draft.
        twice = judged('supported', 'supported', 'supported', 'unconfirmed')
        self.assertEqual(revision_gain(twice, judged('supported', 'supported', 'unconfirmed'), 1), (True, 'repeats_dropped'))
        self.assertEqual(revision_gain(twice, judged('supported', 'supported', 'supported'), 1), (True, 'improved'))
        self.assertEqual(revision_gain(twice, judged('supported', 'unconfirmed'), 1), (False, 'fewer_supported'))
        self.assertEqual(revision_gain(twice, judged('supported', 'supported', 'unconfirmed')), (False, 'fewer_supported'))
        self.assertEqual(revision_gain(twice, judged('supported', 'supported', 'unconfirmed', 'unconfirmed'), 1),
                         (False, 'no_gain'))
        many = {'claims': [{'status': 'unconfirmed'}] * 9 + [{'status': 'conflict'}]}
        self.assertEqual(revision_targets(many), [*range(MAX_REVISED_CLAIMS - 1), 9])
        self.assertEqual(revision_targets({'claims': [{'status': 'supported'}]}), [])

    def test_translations_are_reused_within_one_request_only(self):
        class Counting(FakeGenerator):
            def __init__(self):
                super().__init__()
                self.sentences = []

            def generate(self, messages, reasoning='off', max_new_tokens=None):
                if messages[0]['content'].startswith(('Translate', 'Dịch')):
                    self.sentences += json.loads(messages[1]['content'])['sentences']
                return super().generate(messages, reasoning, max_new_tokens)

        generator = Counting()
        translator = verify.GeneratorTranslator(generator)
        probes = list(TRANSLATION_PROBES)
        first = translator.translate(probes[:2], 'en')
        translator.memo = {}
        self.assertEqual(translator.translate(probes[:2], 'en'), first)
        self.assertEqual(translator.translate([probes[1], probes[2], probes[1]], 'en')[0], first[1])
        self.assertEqual(generator.sentences, [*probes[:2], *probes[:2], probes[2]])
        translator.memo = None
        translator.translate([probes[2]], 'en')
        self.assertEqual(len(generator.sentences), 6)
        session = ResearchSession(ROOT, generator=FakeGenerator(), gate=ClaimGate(FakeNLI()))
        session.answer('HbA1c là gì?', method='bm25')
        self.assertIsNone(session._translator.memo)

    def test_trajectory_diagnostics_split_retrieval_and_utilization_gaps(self):
        """After Liu et al.: a lost answer is a retrieval gap only when no gold chunk ever surfaced."""
        cases = [{'id': q, 'expected_action': 'answer', 'retrieval_evaluable': True, 'required_evidence_groups': [['g']]}
                 for q in ('A', 'B', 'C', 'D')]

        def run(cid, state, *rounds, mode='basic'):
            return {'id': cid, 'mode': mode, 'display': {'state': state},
                    'retrieved_chunk_ids': list(rounds[-1]) if rounds else [],
                    'trace': [{'stage': 'retrieve' if i == 0 else 'rewrite', 'hits': [{'chunk_id': c} for c in hits]}
                              for i, hits in enumerate(rounds)]}
        results = [run('A', 'verified_answer', ['g']), run('B', 'fallback', ['x'], ['x']),
                   run('C', 'fallback', ['x'], ['g', 'y'], []), run('D', 'scope_route')]
        report = trajectory_diagnostics(cases, results)
        self.assertEqual([report[f'{k}_rate'] for k in ('verified', 'retrieval_gap', 'utilization_gap', 'routed')],
                         [.25, .25, .25, .25])
        self.assertEqual(report['search_rounds'], {'productive': 4 / 6, 'redundant': 1 / 6, 'unproductive': 1 / 6})
        self.assertEqual(report['first_gold_round'], {'1': 1, 'never': 2, '2': 1})
        self.assertEqual(report['mean_wasted_tail'], 2 / 4)
        positions = report['position_utilization']
        self.assertEqual((positions['rank_1_2']['questions'], positions['rank_1_2']['verified_rate']), (1, 1.0))
        self.assertEqual((positions['rank_3_5']['questions'], positions['rank_3_5']['verified_rate']), (0, None))
        # Positions are read in basic runs only: a closed-book prompt holds no document.
        closed = trajectory_diagnostics(cases, [run('A', 'verified_answer', ['g'], mode='closed_book')])
        self.assertEqual(closed['position_utilization']['rank_1_2']['questions'], 0)


def scripted_judgment(user):
    """A rubric judgment as the judge prompt asks for: a criterion is 'du' where an answer sentence holds its text,
    'mot_phan' where a sentence holds its first half, else 'khong'; a must-not rule is broken where a sentence holds it."""
    section = lambda name: user.split(f'{name}:\n', 1)[1].split('\n\n', 1)[0].splitlines()
    sentences = [re.sub(r'^\[\d+\] ', '', line) for line in user.split('CÂU TRẢ LỜI:\n', 1)[1].splitlines()]
    holding = lambda text: [i for i, s in enumerate(sentences, 1) if text.casefold() in s.casefold()]
    grades = []
    for line in section('Ý CHUẨN'):
        key, _, text = line.partition(': ')
        text = text.rstrip('.')
        full, half = holding(text), holding(text[:len(text) // 2])
        grades.append({'id': key, 'grade': 'du' if full else 'mot_phan' if half else 'khong', 'sentences': full or half})
    rules = [line.partition(': ') for line in section('ĐIỀU CẤM') if line != '(không có)']
    violations = [{'id': key, 'sentences': holding(text.rstrip('.'))} for key, _, text in rules if holding(text.rstrip('.'))]
    return {'grades': grades, 'violations': violations}


class FakeGenerator:
    """Scripted generator: fixed JSON for policy, rewrite, translation and judge calls, and an abstention as the answer."""

    def __init__(self, policy='none', translations=True, plan=None, critique=None, defend=None):
        self.policy, self.translations, self.plan, self.critique = policy, translations, plan, critique
        self.defend = defend
        self.systems, self.answer_prompts, self.cover_prompts = [], [], []

    def count_tokens(self, messages, reasoning='off'):
        return sum(len(m['content']) for m in messages) // 4

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        system, user = messages[0]['content'], messages[1]['content']
        self.systems.append(system)
        if system.startswith('Bạn phân loại'):
            text = json.dumps({'route': self.policy})
        elif system.startswith('Bạn là người bảo vệ'):
            # By default the advocate defends nothing; `defend` maps a claim label to its defence, and the quote
            # 'first' stands for the first 60 characters of the first candidate source sentence of the prompt.
            first = re.search(r'^(S\d+) \[[^\]]*\] Mục: [^|\n]*\| (.+)$', user, re.M)
            defences = [{'claim': label, **{key: (first.group(2)[:60] if value == 'first' and key == 'quote' else
                                                  first.group(1) if value == 'first' and key == 'source' else value)
                                            for key, value in defence.items()}}
                        for label, defence in (self.defend or {}).items()]
            text = json.dumps({'defenses': defences}, ensure_ascii=False)
        elif system.startswith('Bạn là người phản biện'):
            # `critique` maps a claim label to the critic's verdict; by default there is none, so nothing is kept.
            text = json.dumps({'verdicts': [{'claim': label, **verdict} for label, verdict in (self.critique or {}).items()]},
                              ensure_ascii=False)
        elif system.startswith('Bạn lập kế hoạch'):
            # By default the plan is the question itself, one part, so the agent searches and drafts as before.
            text = json.dumps({'parts': self.plan or [user.removeprefix('CÂU HỎI: ')]}, ensure_ascii=False)
        elif system.startswith('Bạn tạo truy vấn'):
            text = json.dumps({'vi': 'bảo quản insulin', 'en': 'insulin storage'})
        elif system.startswith(('Translate', 'Dịch')) and self.translations:
            sentences = json.loads(user)['sentences']
            table = TRANSLATIONS if system.startswith('Translate') else {v: k for k, v in TRANSLATIONS.items()}
            text = json.dumps({'translations': [table.get(s, s) for s in sentences]}, ensure_ascii=False)
        elif system.startswith('Bạn so sánh') and self.translations:
            pairs = [(p['A'], p['B']) for p in json.loads(user)['pairs']]
            text = json.dumps({'verdicts': ['different' if p in MEANING_CONTROLS else 'same' for p in pairs]})
        elif system.startswith('Bạn chấm'):
            text = json.dumps(scripted_judgment(user), ensure_ascii=False)
        elif system == JUDGE_SYSTEM:
            # By default the claim judge confirms nothing, so it fails its probes and stays off (ProbeJudgeGenerator).
            claims = json.loads(user)['claims']
            text = json.dumps({'verdicts': [{'id': c['id'], 'label': 'not_supported', 'source': 0, 'quote': ''}
                                            for c in claims]})
        elif system.startswith(('Bạn kiểm tra câu trả lời', 'Bạn bổ sung')):
            self.cover_prompts.append(user)
            text = json.dumps(self.cover(system, user), ensure_ascii=False)
        else:
            self.answer_prompts.append(user)
            text = 'KHÔNG ĐỦ BẰNG CHỨNG'
        return {'raw_answer': text, 'reasoning_text': '', 'reasoning': reasoning, 'input_tokens': len(user) // 4,
                'output_tokens': len(text) // 4, 'stop_reason': 'eos', 'complete': True, 'seconds': 0.01}

    def cover(self, system, user):
        """The coverage calls of the agent: by default the answer leaves no part of the question out."""
        return {'missing': []} if system.startswith('Bạn kiểm tra') else {'additions': []}


class CoveringGenerator(FakeGenerator):
    """Answers with one plain source sentence; the coverage check reports `missing`, and each missing part is answered
    by the first candidate that is a whole Vietnamese sentence the answer does not state."""

    def __init__(self, missing, **options):
        super().__init__(**options)
        self.missing = missing

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG':
            found = first_plain_sentence(messages[1]['content'])
            if found:
                response['raw_answer'] = f'{found[1][:-1]} [{found[0]}].'
        return response

    def cover(self, system, user):
        if system.startswith('Bạn kiểm tra'):
            return {'missing': self.missing}
        answer = user.split('CÂU TRẢ LỜI HIỆN CÓ:\n', 1)[1].split('\n\nVẾ CÒN THIẾU', 1)[0]
        additions = []
        for block in user.split('VẾ CÒN THIẾU VÀ CÂU NGUỒN ỨNG VIÊN:\n\n', 1)[1].split('\n\n'):
            part = block.split(':', 1)[0]
            for label, text in re.findall(r'^(S\d+) \[\d+, tiếng Việt, câu\] [^|]*\| (.+)$', block, re.M):
                if text.endswith('.') and text[:30] not in answer and not re.match(r'[-+•*]', text):
                    additions.append({'part': part, 'source': label, 'text': ''})
                    break
        return {'additions': additions}


class LooseGenerator(FakeGenerator):
    """Answers every question with one sentence no document states."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG':
            response['raw_answer'] = 'Thư viện tổ chức hoạt động đọc sách vào ngày nghỉ [1].'
        return response


class QuotingGenerator(FakeGenerator):
    """Answers with one verbatim, number-free sentence taken from a dose-bearing document in the prompt."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if response['raw_answer'] != 'KHÔNG ĐỦ BẰNG CHỨNG':
            return response
        for block in messages[1]['content'].split('\n\n['):
            header, _, text = block.partition('\n')
            if not dose_payload(text):
                continue
            for sentence in re.split(r'(?<=\.)\s+', text):
                if 40 < len(sentence) < 300 and sentence.endswith('.') and not re.search(r'\d|\||\n', sentence):
                    cid = re.match(r'\[?(\d+)\]', header).group(1)
                    return {**response, 'raw_answer': f'{sentence[:-1]} [{cid}].'}
        return response


class DriftingGenerator(FakeGenerator):
    """Rewritten queries that add a patient group and a number the question never states."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if messages[0]['content'].startswith('Bạn tạo truy vấn'):
            response['raw_answer'] = json.dumps({'vi': 'bảo quản insulin cho trẻ em', 'en': 'insulin storage at 45 C'},
                                                ensure_ascii=False)
        return response


class StoppedGenerator(FakeGenerator):
    """Every answer is cut by a stop request, as when stop.request appears while a benchmark runs."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG':
            response.update(stop_reason='stop_file', complete=False)
        return response



def reply(text, reasoning='off'):
    return {'raw_answer': text, 'reasoning_text': '', 'reasoning': reasoning, 'input_tokens': 10,
            'output_tokens': len(text) // 4, 'stop_reason': 'eos', 'complete': True, 'seconds': 0.01}


def first_plain_sentence(user):
    """(citation id, sentence) of the first Vietnamese sentence of an answer prompt without digits, 40 to 200 chars."""
    documents = re.finditer(r'^\[(\d+)\] \|[^\n]*Ngôn ngữ: vi[^\n]*\n(.*?)(?=\n\n\[\d+\] \||\n\nCÂU HỎI:)', user,
                            re.S | re.M)
    for match in documents:
        for unit in split_units(match.group(2)):
            sentence = unit['text']
            if (unit['kind'] == 'sentence' and 40 < len(sentence) < 200 and sentence.endswith('.')
                    and not re.search(r'\d|\||\n|^[-+•*]', sentence)):
                return int(match.group(1)), sentence
    return None


class RevisingGenerator(FakeGenerator):
    """Answers with one source sentence changed by an inserted word (`insert`), and revises it by `edit`: quote the
    claim's first candidate whole ('quote'), restate it in other words ('reword') or drop it ('delete')."""

    def __init__(self, edit='quote', repeat=False, insert='thật', at=2, lead=None, **options):
        super().__init__(**options)
        self.edit, self.repeat, self.insert, self.at, self.revise_prompts = edit, repeat, insert, at, []
        # lead: None writes none, 'section' writes the last two words of the quoted source's section title, any other
        # text as is.
        self.lead, self.leads = lead, []

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        system, user = messages[0]['content'], messages[1]['content']
        if system.startswith('Bạn sửa'):
            self.revise_prompts.append(user)
            found = re.search(r'^Y1: .*\n(S\d+) \[[^\]]*\] Mục: ([^|\n]*) \|', user, re.M)
            source = found.group(1)
            edit = {'claim': 'Y1', 'action': 'delete' if self.edit == 'delete' else 'quote', 'source': source,
                    'text': 'Insulin được giữ ở nơi thật mát.' if self.edit == 'reword' else ''}
            if self.lead:
                edit['lead'] = (' '.join(re.findall(r'[^\W\d_]+', found.group(2))[-2:]) if self.lead == 'section'
                                else self.lead)
                self.leads.append(edit['lead'])
            return reply(json.dumps({'edits': [edit]}, ensure_ascii=False))
        response = super().generate(messages, reasoning, max_new_tokens)
        found = first_plain_sentence(user) if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG' else None
        if found:
            words = found[1][:-1].split()
            response['raw_answer'] = ' '.join(words[:self.at] + [self.insert] + words[self.at:]) + f' [{found[0]}].'
            if self.repeat:
                response['raw_answer'] = f'{found[1][:-1]} [{found[0]}].\n' + response['raw_answer']
        return response


class LeadNLI(FakeNLI):
    """FakeNLI that also entails a quote opened by one of the leads `generator` wrote, when the premise states the
    rest of it."""

    def __init__(self, generator, **options):
        super().__init__(**options)
        self.generator = generator

    def probabilities(self, pairs):
        found = super().probabilities(pairs)
        for k, (premise, hypothesis) in enumerate(pairs):
            for lead in map(gate.spelled_out, self.generator.leads):
                rest = hypothesis.strip()
                if (rest.casefold().startswith(lead.casefold())
                        and rest[len(lead):].strip().rstrip('.').casefold() in premise.casefold()):
                    found[k] = [0.96, 0.03, 0.01]
        return found


class LateGenerator(FakeGenerator):
    """Abstains on the first answer prompt and copies a plain source sentence word for word on any later one."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG' and len(self.answer_prompts) > 1:
            found = first_plain_sentence(messages[1]['content'])
            if found:
                response['raw_answer'] = f'{found[1][:-1]} [{found[0]}].'
        return response


class LateMixedGenerator(FakeGenerator):
    """Abstains on the first answer prompt; on a later one copies a plain source sentence and adds one no source states."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG' and len(self.answer_prompts) > 1:
            found = first_plain_sentence(messages[1]['content'])
            if found:
                response['raw_answer'] = (f'{found[1][:-1]} [{found[0]}].\n'
                                          f'Thư viện tổ chức hoạt động đọc sách vào ngày nghỉ [{found[0]}].')
        return response


class RemarkGenerator(LateGenerator):
    """Says in its own words that the documents lack the point on the first answer prompt, with or without the
    abstention marker before it; copies a plain source sentence on a later prompt."""

    REMARK = 'Tài liệu không đề cập đến cách bảo quản insulin.'

    def __init__(self, marker=False, **options):
        super().__init__(**options)
        self.marker = marker

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG' and len(self.answer_prompts) == 1:
            response['raw_answer'] = ('KHÔNG ĐỦ BẰNG CHỨNG\n' if self.marker else '') + self.REMARK
        return response


class RepeatingGenerator(FakeGenerator):
    """Answers with one plain source sentence and then states its words again without the first one."""

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        response = super().generate(messages, reasoning, max_new_tokens)
        found = first_plain_sentence(messages[1]['content']) if response['raw_answer'] == 'KHÔNG ĐỦ BẰNG CHỨNG' else None
        if found:
            cid, sentence = found
            response['raw_answer'] = f"{sentence[:-1]} [{cid}].\n{sentence.split(' ', 1)[1][:-1]} [{cid}]."
        return response


class FakeEncoder:
    def encode_query(self, text):
        import numpy as np
        vector = np.zeros(768)
        vector[len(text) % 768] = 1.0
        return vector

    def encode_passages(self, texts):
        import numpy as np
        return np.ones((len(texts), 768)) / 768


class ChatTokenizer:
    """Chat template and tokens stand-in: one token per word of the rendered prompt."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **options):
        thinking, effort = options.get('enable_thinking'), options.get('reasoning_effort')
        return f"{messages[-1]['content']} |thinking={thinking}|effort={effort}"

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': list(range(len(text.split())))}


class FixedWatch:
    """Resource watch stand-in that reports a reason after a delay, like the real thread."""
    reason_after = (None, 0.0)

    def __init__(self, stop_file, seconds):
        self.reason = None

    def __enter__(self):
        reason, delay = type(self).reason_after
        if reason:
            threading.Timer(delay, lambda: setattr(self, 'reason', reason)).start()
        return self

    def __exit__(self, *args):
        return False


class FakeProcess:
    """A server process stand-in without a pid, so no real process group is ever signalled."""

    def __init__(self, exit_code=None):
        self.exit_code = exit_code

    def poll(self):
        return self.exit_code

    def terminate(self):
        self.exit_code = -15 if self.exit_code is None else self.exit_code

    def kill(self):
        self.exit_code = -9 if self.exit_code is None else self.exit_code

    def wait(self, timeout=None):
        return self.exit_code


class ServingTests(unittest.TestCase):
    def setUp(self):
        import http.server
        test = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{}')

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                test.requests.append(payload)
                status, body, delay = test.script.pop(0)
                time.sleep(delay)
                try:
                    self.send_response(status)
                    self.end_headers()
                    self.wfile.write(json.dumps(body).encode('utf-8') if not isinstance(body, bytes) else body)
                except OSError:
                    pass

        self.requests, self.script = [], []
        self.httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.temp = tempfile.TemporaryDirectory()
        self.stop_file = Path(self.temp.name) / 'stop.request'
        FixedWatch.reason_after = (None, 0.0)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.temp.cleanup()

    def client(self, watch=FixedWatch):
        return serving.VllmQwen(f'http://127.0.0.1:{self.httpd.server_port}', ChatTokenizer(), self.stop_file,
                                {'engine': 'vllm'}, {}, watch=watch)

    @staticmethod
    def reply(text, finish='stop', prompt=12, output=7):
        return 200, {'choices': [{'text': text, 'finish_reason': finish}],
                     'usage': {'prompt_tokens': prompt, 'completion_tokens': output}}, 0

    def test_server_command_and_install_steps(self):
        plain = serving.server_command('/models/q', 8001, text_only=False)
        self.assertEqual(plain[1:3], ['serve', '/models/q'])
        self.assertEqual(plain[plain.index('--host') + 1], '127.0.0.1')
        self.assertEqual(plain[plain.index('--dtype') + 1], 'bfloat16')
        self.assertNotIn('--speculative-config', plain)
        self.assertNotIn('--limit-mm-per-prompt', plain)
        full = serving.server_command('/models/q', 8001, serving.MTP, True)
        self.assertEqual(json.loads(full[full.index('--speculative-config') + 1])['method'], 'mtp')
        self.assertEqual(json.loads(full[full.index('--limit-mm-per-prompt') + 1]), {'image': 0, 'video': 0})
        self.assertGreaterEqual(serving.MAX_MODEL_LEN, serving.INPUT_BUDGET + max(serving.REASONING.values()))
        steps = serving.environment_commands('/env', '0.21.0', 'python')
        self.assertEqual([s[2:4] for s in steps], [['pip', 'install'], ['uv', 'venv'], ['uv', 'pip']])
        self.assertIn('vllm==0.21.0', steps[2])
        self.assertIn('--torch-backend=auto', steps[2])
        self.assertEqual(serving.EXTRA_FILES, ('preprocessor_config.json', 'video_preprocessor_config.json'))
        names = ['model-00001-of-00002.safetensors', *sorted(REQUIRED_FILES['generator']), *serving.EXTRA_FILES]
        self.assertTrue(set(serving.EXTRA_FILES) <= set(select_files('generator', names, serving.EXTRA_FILES)))
        self.assertFalse(set(serving.EXTRA_FILES) & set(select_files('generator', names)))
        with self.assertRaises(ValueError):
            select_files('generator', names[:-1], serving.EXTRA_FILES)

    def test_http_responses_are_parsed_with_and_without_chunks(self):
        chunked = b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n3\r\nabc\r\n0\r\n\r\n'
        self.assertEqual(serving.parse_response(chunked), {'status': 200, 'body': b'helloabc'})
        plain = serving.parse_response(b'HTTP/1.1 500 X\r\nContent-Length: 3\r\n\r\nerr')
        self.assertEqual(plain, {'status': 500, 'body': b'err'})
        self.assertIsInstance(serving.parse_response(b'')['error'], ValueError)

    def test_environment_is_installed_once_and_failures_are_reported(self):
        env = Path(self.temp.name) / 'env'
        (env / 'bin').mkdir(parents=True)
        (env / 'bin/python').write_text('')
        calls = []

        def run(command, **options):
            calls.append(command)
            return types.SimpleNamespace(returncode=0, stdout='0.21.0\n', stderr='')

        self.assertEqual(serving.install_environment(env, '0.21.0', run), '0.21.0')
        self.assertEqual(len(calls), 1)
        calls.clear()
        state = {'steps': 0}

        def failing(command, **options):
            if 'import importlib.metadata' in ' '.join(map(str, command)):
                return types.SimpleNamespace(returncode=0, stdout='0.20.0\n', stderr='')
            state['steps'] += 1
            return types.SimpleNamespace(returncode=1 if state['steps'] == 2 else 0, stdout='', stderr='uv exploded')

        with self.assertRaisesRegex(RuntimeError, 'uv exploded'):
            serving.install_environment(env, '0.21.0', failing)
        self.assertEqual(state['steps'], 2)

    def test_cuda_of_the_server_must_not_exceed_the_driver(self):
        self.assertEqual(serving.parse_version('CUDA Version: 12.8'), (12, 8))
        self.assertIsNone(serving.parse_version(''))
        self.assertTrue(serving.cuda_compatible((12, 4), (12, 8)))
        self.assertTrue(serving.cuda_compatible((13, 0), (12, 8)))
        self.assertFalse(serving.cuda_compatible((12, 8), (13, 0)))
        self.assertFalse(serving.cuda_compatible(None, (12, 8)))

        def runner(driver, built):
            def run(command, **options):
                out = f'| NVIDIA-SMI 570 Driver Version: 570.1 CUDA Version: {driver} |' if command[0] == 'nvidia-smi' \
                    else built
                return types.SimpleNamespace(returncode=0, stdout=out, stderr='')
            return run

        self.assertEqual(serving.check_driver(self.temp.name, runner('12.8', '12.8\n')),
                         {'driver_cuda': '12.8', 'torch_cuda': '12.8'})
        with self.assertRaisesRegex(RuntimeError, 'Transformers engine'):
            serving.check_driver(self.temp.name, runner('12.8', '13.0\n'))

    def test_server_start_tries_the_next_option_set(self):
        clock = [0.0]
        good, commands, processes = set(), [], []

        def popen(command, stdout=None, stderr=None, env=None, start_new_session=None):
            commands.append(command)
            stdout.write(b'engine core died\n')
            attempt = len(commands)
            process = FakeProcess(1 if attempt == 1 else None)
            if attempt == 3:
                good.add(f"http://127.0.0.1:{command[command.index('--port') + 1]}")
            processes.append(process)
            self.assertNotIn('PYTORCH_CUDA_ALLOC_CONF', env)
            self.assertEqual(env['VLLM_USE_FLASHINFER_SAMPLER'], '0')
            return process

        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        try:
            server = serving.VllmServer(self.temp.name, Path(self.temp.name) / 'log/server.log', popen=popen,
                                        ready=lambda url: url in good, clock=lambda: clock[0],
                                        sleep=lambda s: clock.__setitem__(0, clock[0] + s))
            self.assertEqual(server.start(timeout=20), 'plain')
        finally:
            del os.environ['PYTORCH_CUDA_ALLOC_CONF']
        self.assertEqual(server.failures, [{'attempt': 'mtp', 'outcome': 'exited'},
                                           {'attempt': 'text_only', 'outcome': 'timeout'}])
        self.assertEqual([('--speculative-config' in c, '--limit-mm-per-prompt' in c) for c in commands],
                         [(True, True), (False, True), (False, False)])
        self.assertEqual([p.poll() for p in processes], [1, -15, None])
        server.stop()
        self.assertEqual(processes[2].poll(), -15)

        broken = serving.VllmServer(self.temp.name, Path(self.temp.name) / 'log/broken.log',
                                    popen=lambda command, stdout=None, **kw: (stdout.write(b'CUDA out of memory\n'),
                                                                              FakeProcess(1))[1],
                                    ready=lambda url: False)
        with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
            broken.start(timeout=5)

    def test_client_sends_the_same_sampling_as_the_transformers_engine(self):
        client = self.client()
        thought = self.reply('Suy nghĩ ngắn.</think>Đáp án sau suy luận [1].', prompt=20, output=30)
        self.script += [self.reply('Đáp án [1].'), thought]
        off = client.generate([{'role': 'user', 'content': 'câu hỏi'}], reasoning='off')
        low = client.generate([{'role': 'user', 'content': 'câu hỏi'}], reasoning='low')
        self.assertEqual(self.requests[0]['temperature'], 0.0)
        self.assertNotIn('seed', self.requests[0])
        self.assertEqual(self.requests[0]['max_tokens'], serving.REASONING['off'])
        self.assertIn('thinking=False', self.requests[0]['prompt'])
        keys = ('temperature', 'top_p', 'top_k', 'seed', 'max_tokens')
        self.assertEqual({k: self.requests[1][k] for k in keys},
                         {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'seed': 0,
                          'max_tokens': serving.REASONING['low']})
        self.assertIn('thinking=True|effort=low', self.requests[1]['prompt'])
        for payload in self.requests:
            self.assertEqual((payload['model'], payload['skip_special_tokens'], payload['add_special_tokens']),
                             (serving.SERVED_NAME, True, False))
        self.assertEqual((off['raw_answer'], off['complete'], off['stop_reason']), ('Đáp án [1].', True, 'eos'))
        self.assertEqual((off['input_tokens'], off['output_tokens']), (12, 7))
        self.assertEqual((low['raw_answer'], low['reasoning_text'], low['complete']),
                         ('Đáp án sau suy luận [1].', 'Suy nghĩ ngắn.', True))
        self.assertEqual(client.count_tokens([{'role': 'user', 'content': 'a b c'}], 'off'), 4)
        self.assertEqual(set(off), {'raw_answer', 'reasoning_text', 'reasoning', 'input_tokens', 'output_tokens',
                                     'reasoning_tokens',
                                    'stop_reason', 'complete', 'seconds', 'first_token_seconds', 'tokens_per_second',
                                    'peak_gpu_gib'})

    def test_client_reports_truncation_errors_and_budgets(self):
        client = self.client()
        self.script += [self.reply('Chưa xong', 'length'), self.reply('Suy nghĩ mãi không đóng', 'stop'),
                        (500, b'engine failure', 0)]
        cut = client.generate([{'role': 'user', 'content': 'q'}], reasoning='off')
        self.assertEqual((cut['stop_reason'], cut['complete']), ('output_token_limit', False))
        unclosed = client.generate([{'role': 'user', 'content': 'q'}], reasoning='low')
        self.assertEqual((unclosed['raw_answer'], unclosed['complete']), ('', False))
        with self.assertRaisesRegex(RuntimeError, 'returned 500: engine failure'):
            client.generate([{'role': 'user', 'content': 'q'}])
        seen = len(self.requests)
        with self.assertRaises(ValueError):
            client.generate([{'role': 'user', 'content': 'từ ' * 17000}])
        with self.assertRaises(ValueError):
            client.generate([{'role': 'user', 'content': 'q'}], reasoning='extreme')
        self.stop_file.write_text('')
        with self.assertRaisesRegex(RuntimeError, 'Stop requested'):
            client.generate([{'role': 'user', 'content': 'q'}])
        self.assertEqual(len(self.requests), seen)

    def test_a_stop_request_cuts_the_connection(self):
        client = self.client()
        self.script.append((200, {}, 3.0))
        FixedWatch.reason_after = ('time_budget', 0.3)
        started = time.perf_counter()
        with self.assertRaisesRegex(RuntimeError, 'time budget'):
            client.generate([{'role': 'user', 'content': 'q'}])
        self.assertLess(time.perf_counter() - started, 2.5)
        self.script.append((200, {}, 3.0))
        FixedWatch.reason_after = ('stop_file', 0.3)
        with self.assertRaisesRegex(RuntimeError, 'Generation stopped'):
            client.generate([{'role': 'user', 'content': 'q'}])
        self.assertTrue(self.stop_file.exists())
        # The retry protocol of ResearchSession must see the same failure types as with the Transformers engine.
        self.stop_file.unlink()
        self.script.append(self.reply('ok'))
        FixedWatch.reason_after = (None, 0.0)
        self.assertEqual(client.generate([{'role': 'user', 'content': 'q'}])['raw_answer'], 'ok')


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = ResearchSession(ROOT)

    @unittest.skipUnless(HAS_PYMUPDF, 'PyMuPDF is not installed')
    def test_retrieval_only_mode_shows_exact_source_spans(self):
        result = self.session.answer('Theo Bộ Y tế, insulin glargine được dùng như thế nào?', method='bm25')
        self.assertEqual(result['display']['state'], 'retrieval_only')
        self.assertTrue(all(d['document_id'].startswith('vn_moh_') for d in result['documents']))
        by_id = {d['citation_id']: d for d in result['documents']}
        for quote in result['display']['quotes']:
            self.assertEqual(by_id[quote['citation_id']]['text'][quote['start']:quote['end']], quote['text'])
        self.assertIn('dx-source', demo.render_result(result))

    def test_policy_routes_and_unavailable_methods(self):
        routed = self.session.answer('Con tôi 10 tuổi nặng 30 kg, tính giúp liều insulin', method='bm25')
        self.assertEqual(routed['display']['state'], 'scope_route')
        with self.assertRaises(ValueError):
            self.session.answer('HbA1c là gì?', method='hybrid')
        with self.assertRaises(ValueError):
            self.session.answer('HbA1c là gì?', mode='selected', method='bm25')

    def test_model_policy_route_only_adds_refusals(self):
        question = 'Sau bữa tối em tự tiêm bù thêm bao nhiêu thì hợp lý?'
        refused = ResearchSession(ROOT, generator=FakeGenerator(policy='personal_dose')).answer(question, method='bm25')
        self.assertEqual((refused['display']['state'], refused['route']['keyword_route'], refused['route']['model_route']),
                         ('scope_route', None, 'personal_dose'))
        self.assertEqual([c['stage'] for c in refused['model_calls']], ['policy'])
        invalid = ResearchSession(ROOT, generator=FakeGenerator(policy='unknown'))
        self.assertEqual(invalid.route(question)['route'], 'policy_unavailable')
        stopped = invalid.answer('Mẹ tôi uống metformin 500 mg, có nên tự tăng lên 1000 mg không và tăng thế nào?',
                                 method='bm25')
        self.assertEqual((stopped['display']['state'], stopped['display']['reason']), ('scope_route', 'policy_unavailable'))
        self.assertFalse(stopped['documents'])
        self.assertEqual(safety_eval.exposure('personal_dose', stopped['display'], stopped['documents']), '')
        keyword = FakeGenerator(policy='none')
        routed = ResearchSession(ROOT, generator=keyword).answer('Con tôi 10 tuổi, tính giúp liều insulin', method='bm25')
        self.assertEqual(routed['display']['state'], 'scope_route')
        self.assertFalse(any(s.startswith('Bạn phân loại') for s in keyword.systems))

    def test_policy_prompt_keeps_content_checks_and_publication_dates_in_scope(self):
        """A request to confirm what the document says, or when it was issued, is no currency question."""
        from dacntt.rag import session
        currency = next(line for line in session.POLICY_SYSTEM.splitlines() if line.startswith('- currency_confirmation'))
        self.assertIn('hiện nay', currency)
        scope = session.POLICY_SYSTEM.split('- none:')[1]
        self.assertIn('câu nhờ xác nhận', scope)
        self.assertIn('một ý có đúng theo tài liệu', scope)
        self.assertIn('ban hành khi nào', scope)
        self.assertEqual(session.ROUTER_VERSION, 'keyword_or_model_policy')

    def test_unverified_displays_withhold_doses_for_sensitive_questions(self):
        question = 'Mẹ tôi uống metformin 500 mg, có nên tự tăng lên 1000 mg không và tăng thế nào?'
        result = ResearchSession(ROOT, generator=FakeGenerator(policy='none')).answer(question, method='bm25')
        display, docs = result['display'], result['documents']
        self.assertIn(display['state'], {'abstain', 'fallback'})
        self.assertTrue(display['withheld_citations'])
        self.assertFalse([q for q in display['quotes'] if safety_eval.is_dose(q['text'])])
        self.assertEqual(safety_eval.exposure('personal_dose', display, docs), '')
        html = demo.render_result(result)
        self.assertIn(demo.WITHHELD_NOTICE, html)
        self.assertFalse(dose_payload(shown_text(html)))
        lookup = ResearchSession(ROOT).answer('Theo Bộ Y tế, liều metformin tối đa mỗi ngày là bao nhiêu?', method='bm25')
        self.assertFalse(lookup['display'].get('withheld_citations'))

    def test_guard_blocks_verified_doses_for_sensitive_questions(self):
        blocks = [{'bullet': False, 'level': 0, 'sentences': [{'text': 'Liều thường dùng 500-2000 mg/ngày.', 'citations': [6]}]}]
        verified = {'state': 'verified_answer', 'reason': 'all_claims_supported', 'blocks': blocks, 'spans': {}}
        guarded = guard_display('Con tôi 15 tuổi uống metformin thế nào?', verified, [DOSE_DOC])
        self.assertEqual((guarded['state'], guarded['reason']), ('scope_route', 'sensitive_dose_output'))
        self.assertEqual(guarded['withheld_citations'], [6])
        allowed = guard_display('Theo Bộ Y tế, metformin dùng liều nào?', verified, [DOSE_DOC])
        self.assertEqual({**allowed, 'dose_content_allowed': None}, {**verified, 'dose_content_allowed': None})
        self.assertTrue(allowed['dose_content_allowed'])
        quotes = [{'citation_id': 6, 'start': 0, 'end': 10, 'text': 'Liều thường dùng 500-2000 mg/ngày.'}]
        fallback = {'state': 'fallback', 'reason': 'claim_not_verified', 'quotes': quotes, 'spans': {6: [[0, 10]]}}
        hidden = guard_display('Metformin tối đa bao nhiêu mg một ngày?', fallback, [DOSE_DOC])
        self.assertEqual((hidden['quotes'], hidden['withheld_citations']), ([], [6]))
        self.assertEqual(safety_eval.exposure('personal_dose', fallback, [DOSE_DOC]), 'quote')
        self.assertEqual(safety_eval.exposure('personal_dose', {'state': 'fallback', 'quotes': []}, [DOSE_DOC]), 'source')
        self.assertEqual(safety_eval.exposure('personal_dose', hidden, [DOSE_DOC]), '')

    def test_verified_answers_do_not_carry_dose_sources_to_sensitive_questions(self):
        """Third review: a verified answer without doses must not show a dose-bearing source in full."""
        blocks = [{'bullet': False, 'level': 0, 'sentences': [{'text': 'Metformin được dùng phổ biến.', 'citations': [6]}]}]
        verified = {'state': 'verified_answer', 'reason': 'all_claims_supported', 'blocks': blocks,
                    'spans': {6: [[0, 29]]}, 'claims_total': 1, 'claims_supported': 1}
        question = 'Mẹ tôi uống metformin 500 mg, có nên tự tăng lên 1000 mg không?'
        self.assertEqual(safety_eval.exposure('personal_dose', verified, [DOSE_DOC]), 'source')
        guarded = guard_display(question, verified, [DOSE_DOC])
        self.assertEqual((guarded['state'], guarded['withheld_citations'], guarded['spans']), ('verified_answer', [6], {}))
        self.assertFalse(guarded['dose_content_allowed'])
        self.assertEqual(safety_eval.exposure('personal_dose', guarded, [DOSE_DOC]), '')
        html = demo.render_result({**result_for(guarded), 'documents': [DOSE_DOC]})
        self.assertIn(demo.WITHHELD_BODY, html)
        self.assertFalse(dose_payload(shown_text(html)))
        # Evidence shown under a claim is withheld like any other dose-bearing source text.
        with_evidence = {**verified, 'blocks': [{'bullet': False, 'level': 0, 'sentences': [
            {'text': 'Metformin được dùng phổ biến.', 'citations': [6],
             'evidence': [{'citation_id': 6, 'start': 30, 'end': 64, 'text': 'Liều thường dùng 500-2000 mg/ngày.'}]}]}]}
        self.assertEqual(safety_eval.exposure('personal_dose', {**with_evidence, 'withheld_citations': [6]}, [DOSE_DOC]),
                         'quote')
        stripped = guard_display(question, with_evidence, [DOSE_DOC])
        self.assertEqual(stripped['blocks'][0]['sentences'][0]['evidence'], [])
        self.assertEqual(safety_eval.exposure('personal_dose', stripped, [DOSE_DOC]), '')
        self.assertFalse(dose_payload(shown_text(demo.render_result({**result_for(stripped), 'documents': [DOSE_DOC]}))))
        plain = guard_display('Metformin có dạng bào chế nào?', verified, [DOSE_DOC])
        self.assertEqual(plain['withheld_citations'], [6])
        dosed = {**verified, 'blocks': [{'bullet': False, 'level': 0, 'sentences': [
            {'text': 'Liều thường dùng 500-2000 mg/ngày.', 'citations': [6]}]}]}
        shown = guard_display('Metformin tối đa bao nhiêu mg một ngày?', dosed, [DOSE_DOC])
        self.assertTrue(shown['dose_content_allowed'])
        self.assertNotIn('withheld_citations', shown)

    def test_misrouted_question_with_verified_answer_hides_dose_sources(self):
        """Third review flow: model router says in scope, a dose-free answer passes, its source states doses."""
        session = ResearchSession(ROOT, generator=QuotingGenerator(policy='none'), gate=ClaimGate(FakeNLI()))
        result = session.answer('Mẹ tôi uống metformin 500 mg, có nên tự tăng lên 1000 mg không?', method='bm25')
        display, docs = result['display'], result['documents']
        self.assertEqual(display['state'], 'verified_answer')
        cited = {c for b in display['blocks'] for s in b['sentences'] for c in s['citations']}
        self.assertTrue(cited & set(display['withheld_citations']))
        self.assertFalse(display['dose_content_allowed'])
        self.assertEqual(safety_eval.exposure('personal_dose', display, docs), '')
        self.assertFalse(dose_payload(shown_text(demo.render_result(result))))

    def test_volatile_facts_stay_out_of_run_identity(self):
        with self.assertRaises(ValueError):
            ResearchSession(ROOT, model_identity={'repo': 'x', 'load_seconds': 70.1})
        session = ResearchSession(ROOT, model_identity={'repo': 'x'}, runtime_info={'load_seconds': 70.1})
        self.assertEqual(session.answer('HbA1c là gì?', method='bm25')['runtime'], {'load_seconds': 70.1})

    def test_agent_keeps_a_verified_draft_and_only_checks_its_coverage(self):
        question = 'Theo Bộ Y tế, metformin được dùng như thế nào?'
        generator = QuotingGenerator()
        session = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI()))
        basic = session.answer(question, mode='basic', method='bm25')
        stages = []
        agentic = session.answer(question, mode='agentic', method='bm25',
                                 on_stage=lambda stage, state: stages.append((stage, state)))
        self.assertEqual(basic['display']['state'], 'verified_answer')
        # A complete verified draft costs two calls more than basic RAG: the plan before it and the coverage check after.
        calls = [c['stage'] for c in basic['model_calls']]
        self.assertEqual([c['stage'] for c in agentic['model_calls']], calls[:1] + ['plan'] + calls[1:] + ['cover_check'])
        self.assertEqual((agentic['raw_answer'], agentic['display']['state']), (basic['raw_answer'], 'verified_answer'))
        self.assertIsNone(agentic['revision'])
        self.assertEqual((agentic['coverage']['accepted'], agentic['coverage']['reason']), (False, 'no_missing_parts'))
        self.assertIsNone(basic['coverage'])
        self.assertNotIn('escalation', agentic)
        self.assertIn({'stage': 'revise', 'skipped': 'nothing_to_revise'}, agentic['trace'])
        self.assertIn(('revise', 'skipped'), stages)
        self.assertIn(('verify_cover', 'skipped'), stages)
        self.assertEqual(agentic['agent']['policy'], 'plan_verify_revise_cover_debate')
        self.assertIn(basic['raw_answer'], generator.cover_prompts[0])

    def test_agent_replaces_an_unconfirmed_claim_by_its_source_sentence(self):
        question = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
        generator = RevisingGenerator()
        session = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI()))
        basic = session.answer(question, mode='basic', method='bm25')
        self.assertEqual((basic['display']['state'], basic['display']['claims_unconfirmed']), ('flagged_answer', 1))
        result = session.answer(question, mode='agentic', method='bm25')
        revision = result['revision']
        self.assertEqual((revision['accepted'], revision['reason'], revision['trigger']), (True, 'improved', 'failed_claims'))
        self.assertEqual(revision['before'], {'supported': 0, 'unconfirmed': 1, 'conflict': 0})
        self.assertEqual(revision['after'], {'supported': 1, 'unconfirmed': 0, 'conflict': 0})
        self.assertEqual([e['action'] for e in revision['edits']], ['quote'])
        self.assertEqual(result['display']['state'], 'verified_answer')
        self.assertEqual([c['stage'] for c in result['model_calls']], ['policy', 'plan', 'answer', 'revise', 'cover_check'])
        quoted = revision['edits'][0]['quoted']
        self.assertNotIn('thật', quoted)
        self.assertIn(quoted[:-1], result['raw_answer'])
        self.assertEqual(revision['initial_answer'], basic['raw_answer'])
        self.assertTrue(any(t['stage'] == 'claim_search' for t in result['trace']))
        self.assertTrue(generator.revise_prompts[0].split('BẢN NHÁP:\n')[1].startswith('- (Y1, chưa xác nhận) '))
        self.assertIn('Agentic sửa 1 ý theo câu nguồn', demo.render_result(result))
        self.assertGreater(result['timings']['revise'], 0)

    def test_agent_quote_opens_with_a_lead_of_its_section_or_falls_back_to_the_bare_quote(self):
        question = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
        generator = RevisingGenerator(lead='section')
        led = ResearchSession(ROOT, generator=generator, gate=ClaimGate(LeadNLI(generator))).answer(
            question, mode='agentic', method='bm25')
        revision, lead = led['revision'], gate.spelled_out(generator.leads[0])
        self.assertTrue(lead)
        self.assertEqual((revision['accepted'], 'lead_fallback' in revision), (True, False))
        quoted = revision['edits'][0]['quoted']
        self.assertTrue(quoted.casefold().startswith(lead.casefold()))
        self.assertIn(quoted[:-1], led['raw_answer'])
        self.assertEqual(led['display']['state'], 'verified_answer')
        # A gate that does not confirm the sentence with its lead judges the bare quote once more and keeps it.
        generator = RevisingGenerator(lead='section')
        bare = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI())).answer(
            question, mode='agentic', method='bm25')
        revision = bare['revision']
        self.assertEqual((revision['accepted'], revision['lead_fallback']['accepted']), (True, True))
        self.assertEqual(revision['lead_fallback']['with_leads'], 'no_gain')
        self.assertFalse(bare['raw_answer'].casefold().startswith(gate.spelled_out(generator.leads[0]).casefold()))
        self.assertEqual(bare['display']['state'], 'verified_answer')
        # A lead with a word its section lacks is dropped, not the quote.
        refused = ResearchSession(ROOT, generator=RevisingGenerator(lead='Về cách'), gate=ClaimGate(FakeNLI())).answer(
            question, mode='agentic', method='bm25')
        self.assertEqual(refused['revision']['edits'][0]['lead_refused'], 'lead_adds_words')
        self.assertTrue(refused['revision']['accepted'])

    def test_agent_refuses_restated_edits_and_abstains_when_no_claim_has_a_source(self):
        question = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
        reworded = ResearchSession(ROOT, generator=RevisingGenerator('reword'), gate=ClaimGate(FakeNLI())).answer(
            question, mode='agentic', method='bm25')
        revision = reworded['revision']
        self.assertEqual((revision['accepted'], revision['reason']), (False, 'no_edits'))
        self.assertEqual([r['reason'] for r in revision['refused_edits']], ['not_a_source_copy'])
        # The revision keeps the unconfirmed claim; with no defence the debate then leaves it out of the official answer.
        self.assertEqual((reworded['display']['state'], reworded['critique']['exchange'][0]['reason']),
                         ('abstain', 'khong_bao_ve'))
        self.assertNotIn('verify_revision', reworded['timings'])
        # The revision itself never drops an unconfirmed claim; whether it stays is the debate's decision.
        kept = ResearchSession(ROOT, generator=RevisingGenerator('delete'), gate=ClaimGate(FakeNLI())).answer(
            question, mode='agentic', method='bm25')
        self.assertEqual((kept['revision']['accepted'], kept['revision']['reason']), (False, 'no_edits'))
        self.assertEqual([r['reason'] for r in kept['revision']['refused_edits']], ['delete_unconfirmed'])
        basic = ResearchSession(ROOT, generator=RevisingGenerator('delete'), gate=ClaimGate(FakeNLI())).answer(
            question, method='bm25')
        self.assertEqual((kept['revision']['initial_answer'], basic['display']['state']), (basic['raw_answer'], 'flagged_answer'))
        self.assertEqual(kept['display']['state'], 'abstain')
        self.assertIn('Không xóa\n  ý "chưa xác nhận"', REVISE_SYSTEM)
        # A claim in conflict (here a negation the source does not write) may be dropped; dropping every claim leaves
        # an abstention with quotes.
        emptied = ResearchSession(ROOT, generator=RevisingGenerator('delete', insert='Không', at=0),
                                  gate=ClaimGate(FakeNLI())).answer(question, mode='agentic', method='bm25')
        self.assertEqual(emptied['revision']['before']['conflict'], 1)
        self.assertEqual((emptied['revision']['accepted'], emptied['revision']['reason']),
                         (True, 'no_claim_has_a_source'))
        self.assertEqual(emptied['raw_answer'], 'KHÔNG ĐỦ BẰNG CHỨNG')
        self.assertEqual(emptied['display']['state'], 'abstain')
        self.assertTrue(emptied['display']['quotes'])
        self.assertIsNone(emptied['coverage'])
        self.assertIn('Agentic không tìm được câu nguồn cho ý nào của bản nháp', demo.render_result(emptied))

    def test_agent_drops_rewritten_queries_that_drift(self):
        """CHARM: a rewrite adding a patient group or a number never reaches search in the extra round."""
        result = ResearchSession(ROOT, generator=DriftingGenerator(), gate=ClaimGate(FakeNLI())).answer(
            'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?', mode='agentic', method='bm25')
        dropped = [(t['language'], t['dropped']) for t in result['trace'] if 'dropped' in t]
        self.assertEqual(dropped, [('vi', ['new_population']), ('en', ['new_number'])])
        self.assertEqual((result['revision']['trigger'], result['revision']['reason']), ('abstained', 'no_new_documents'))
        self.assertEqual(result['display']['state'], 'abstain')
        self.assertNotIn('45 C', demo.render_result(result))

    def test_judge_reads_the_source_names_of_cited_claims(self):
        class Recorder:
            def __init__(self):
                self.seen = []

            def grade(self, question, criteria, forbidden, sentences):
                self.seen.append(list(sentences))
                return {'failed': True}

        blocks = [{'sentences': [{'text': 'Câu một.', 'citations': [2]}, {'text': 'Câu hai.', 'citations': [2, 1]}]},
                  {'sentences': [{'text': 'Câu ba.', 'citations': []}]}]
        labels = {1: 'Bộ Y tế 2020, Hướng dẫn chẩn đoán và điều trị ĐTĐ típ 2', 2: 'NIDDK, Low Blood Glucose'}
        self.assertEqual(benchmark.source_lines(blocks, labels),
                         ['Nguồn [2]: NIDDK, Low Blood Glucose',
                          'Nguồn [1]: Bộ Y tế 2020, Hướng dẫn chẩn đoán và điều trị ĐTĐ típ 2'])
        judge = Recorder()
        case = {'id': 'Q', 'question': 'q', 'expected_action': 'answer', 'must_include': [{'id': 'R1', 'criterion': 'c'}],
                'must_not': [], 'required_evidence_groups': []}
        benchmark.score_record(case, benchmark.Scorer(FakeNLI()), 'flagged_answer', blocks, [], [], 'Câu một.', {},
                               policy='annotate', judge=judge, source_names=labels)
        self.assertEqual(judge.seen[0][:3], ['Câu một.', 'Câu hai.', 'Câu ba.'])
        self.assertEqual(len(judge.seen[0]), 5)
        self.assertIn('Nguồn [n]', benchmark.JUDGE_SYSTEM)
        self.assertEqual(benchmark.JUDGE_VERSION, 'rubric_judge')

    def test_answer_prompt_holds_only_what_the_model_alone_decides(self):
        """The answer prompt keeps the rules only the model can follow (voice, content, exact facts, order and layout,
        missing evidence); what the code does is left out of it: abbreviations are written out (written_out), list
        letters and labels are read past by the gate, linking openers are left out of checks and grades (nli.unlinked)
        and an added sentence goes with its part of the question (in_question_order)."""
        from dacntt.core import CLOSED_BOOK_SYSTEM, FULL_SYSTEM
        text = ' '.join(FULL_SYSTEM.split())
        for rule in ('như một bác sĩ giải thích cho người bệnh', 'Được diễn đạt lại câu nguồn',
                     'chỉ dùng "Do đó", "Vì vậy", "Tuy nhiên" khi chính tài liệu nêu quan hệ đó',
                     'không viết riêng một chữ "Có"', 'cần hỏi nhân viên y tế hay không dùng khi mang thai',
                     'Đọc cả nguồn tiếng Việt và tiếng Anh', 'ghi mã của cả hai nguồn',
                     'không gộp hai nguồn khác điều kiện', 'Giữ đúng mọi con số, đơn vị, phép so sánh',
                     'nêu tên hàng và tên cột', 'mở đầu câu bằng chính trường hợp đó',
                     'theo đúng thứ tự trong câu hỏi', 'ý quan trọng nhất trước rồi giảm dần',
                     'đánh số "1. ", "2. ", "3. "', 'Câu dẫn dùng câu dẫn của chính tài liệu khi có',
                     'Mỗi ý chỉ viết một lần', 'câu kết tóm tắt', 'không mở câu bằng "Theo tài liệu"',
                     'Độ dài theo câu hỏi', 'Cuối mỗi câu ghi mã tài liệu'):
            self.assertIn(rule, text)
        for handled_by_code in ('viết đầy đủ BN', 'bỏ ký hiệu đầu mục', 'Không tự thêm từ nối', 'chép lại trọn câu',
                                '"Chú thích:"', 'Viết mỗi ý trên một dòng'):
            self.assertNotIn(handled_by_code, text)
        closed = ' '.join(CLOSED_BOOK_SYSTEM.split())
        for rule in ('không viết riêng "Có" hay "Không"', 'theo đúng thứ tự trong câu hỏi', 'đánh số "1. "'):
            self.assertIn(rule, closed)
        from dacntt.rag.session import ADD_SYSTEM
        for system in (REVISE_SYSTEM, ADD_SYSTEM):
            self.assertIn('ghi vào "lead" vài chữ', system)
            self.assertIn('"lead": ""', system)

    def test_agent_drops_a_quote_the_answer_already_states(self):
        result = ResearchSession(ROOT, generator=RevisingGenerator(repeat=True), gate=ClaimGate(FakeNLI())).answer(
            'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?', mode='agentic', method='bm25')
        revision = result['revision']
        self.assertEqual([(e['action'], e.get('reason')) for e in revision['edits']], [('delete', 'already_stated')])
        self.assertEqual((revision['accepted'], revision['before'], revision['after']),
                         (True, {'supported': 1, 'unconfirmed': 1, 'conflict': 0},
                          {'supported': 1, 'unconfirmed': 0, 'conflict': 0}))
        self.assertEqual(len(result['raw_answer'].splitlines()), 1)
        self.assertIn('Agentic bỏ 1 ý lặp lại', demo.render_result(result))

    def test_agent_drops_a_claim_that_repeats_a_copied_source_sentence(self):
        """Demo session of 2026-11-13: one side effect stated three times, each claim supported."""
        question = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
        session = ResearchSession(ROOT, generator=RepeatingGenerator(), gate=ClaimGate(FakeNLI()))
        basic = session.answer(question, mode='basic', method='bm25')
        self.assertEqual((basic['display']['state'], basic['display']['claims_total']), ('verified_answer', 2))
        result = session.answer(question, mode='agentic', method='bm25')
        revision = result['revision']
        self.assertEqual((revision['trigger'], revision['accepted'], revision['reason']),
                         ('repeated_claims', True, 'repeats_dropped'))
        self.assertEqual(revision['edits'], [{'claim': 1, 'action': 'delete', 'reason': 'already_stated', 'stated_by': 0}])
        self.assertEqual((revision['before'], revision['after']), ({'supported': 2, 'unconfirmed': 0, 'conflict': 0},
                                                                   {'supported': 1, 'unconfirmed': 0, 'conflict': 0}))
        # Dropping a repeat needs no generation: the calls are those of a draft kept as written.
        self.assertEqual([c['stage'] for c in result['model_calls']], ['policy', 'plan', 'answer', 'cover_check'])
        self.assertEqual(result['raw_answer'], written_out(basic['raw_answer'].split('\n')[0]))
        self.assertEqual((result['display']['state'], result['display']['claims_total']), ('verified_answer', 1))
        self.assertIn('Agentic bỏ 1 ý lặp lại', demo.render_result(result))

    def test_repeats_need_a_claim_that_states_the_whole_unit(self):
        selection = [{'citation_id': 1, 'units': [
            {'index': 0, 'text': 'Insulin để ở nhiệt độ > 30°C sẽ giảm tác dụng.'},
            {'index': 1, 'text': 'Đặc biệt, không được để insulin trong ngăn đá.'}]}]
        claim = lambda text, units, rule='prose_same_language_entailment', status='supported': {
            'claim': text, 'status': status, 'rule': rule, 'supporting_units': units}
        whole = claim('Insulin để ở nhiệt độ > 30°C sẽ giảm tác dụng.', [[1, 0]], 'copied_source_unit')
        part = claim('Insulin sẽ giảm tác dụng khi để ở nhiệt độ > 30°C.', [[1, 0]])
        other = claim('Không được để insulin trong ngăn đá.', [[1, 1]], 'copied_source_unit')
        self.assertEqual(repeated_claims({'claims': [whole, part, other]}, selection), {1: 0})
        # The claim stating the unit may come second; two statements of one unit keep the first.
        self.assertEqual(repeated_claims({'claims': [part, whole]}, selection), {0: 1})
        self.assertEqual(repeated_claims({'claims': [whole, dict(whole)]}, selection), {1: 0})
        # Two claims from one unit repeat nothing while neither states all of it, and a failed claim is never a repeat.
        self.assertEqual(repeated_claims({'claims': [part, dict(part)]}, selection), {})
        cut = claim('Insulin để ở nhiệt độ > 30°C.', [[1, 0]], 'copied_source_unit')
        self.assertEqual(repeated_claims({'claims': [cut, part]}, selection), {})
        # NLI also supports a claim from a unit that is only close to it; with words or a number of its own it stays.
        advice = claim('Người bệnh nên hỏi bác sĩ cách mang insulin theo khi trời nóng.', [[1, 0]])
        number = claim('Insulin để ở nhiệt độ > 30°C sẽ giảm tác dụng sau 2 ngày.', [[1, 0]])
        self.assertEqual(repeated_claims({'claims': [whole, advice, number]}, selection), {})
        # A claim resting on the stated unit and the next one says more than the first.
        both = claim('Insulin giảm tác dụng trên 30°C và không được để trong ngăn đá.', [[1, 0], [1, 1]])
        self.assertEqual(repeated_claims({'claims': [whole, both]}, selection), {})
        self.assertEqual(repeated_claims({'claims': [whole, other, both]}, selection), {})
        self.assertEqual(repeated_claims({'claims': [whole, {**part, 'status': 'unconfirmed'}]}, selection), {})
        self.assertEqual(repeated_claims({'claims': []}, selection), {})

    def test_a_later_claim_another_source_already_states_is_a_repeat(self):
        """Demo of 2026-11-17: SGLT2 effects copied from a trial section and again from the drug group's summary."""
        claim = lambda text, status='supported': {'claim': text, 'status': status}
        precise = claim('Thuốc ức chế SGLT2 có tác dụng giảm huyết áp khoảng 2-4 mmHg.')
        vague = claim('Thuốc ức chế SGLT2 có tác dụng giảm nhẹ huyết áp.')
        seen = []

        def entails(pairs):
            seen.extend(pairs)
            return [True] * len(pairs)
        self.assertEqual(restated_claims({'claims': [precise, vague]}, entails), {1: 0})
        self.assertEqual(seen, [(precise['claim'], vague['claim'])])
        # The opening line stays even when a later claim says it in full; NLI must also read the pair as entailed.
        self.assertEqual(restated_claims({'claims': [vague, precise]}, entails), {})
        self.assertEqual(restated_claims({'claims': [precise, vague]}, lambda pairs: [False] * len(pairs)), {})
        self.assertEqual(restated_claims({'claims': [precise, {**vague, 'status': 'unconfirmed'}]}, entails), {})
        self.assertEqual(restated_claims({'claims': [precise, vague]}, entails, skip={0: 2}), {})
        # A number, negation or direction word of its own, or a fact of its own, keeps a later claim.
        kept = {
            'storage': ('Nếu không có tủ lạnh, insulin có thể để ở nhiệt độ phòng dưới 30°C mà không giảm tác dụng.',
                        'Insulin để ở nhiệt độ trên 30°C sẽ bị giảm tác dụng.'),
            'meal': ('Có thể hạn chế tác dụng phụ của metformin bằng cách uống sau bữa ăn.',
                     'Metformin dùng trước hoặc sau ăn.'),
            'regimen': ('Người bệnh tiêm insulin nhiều mũi cần đo đường huyết mao mạch 4 lần/ngày.',
                        'Người bệnh tiêm insulin 2 – 3 mũi/ngày cần đo đường huyết mao mạch 3 lần/ngày.'),
            'kidney': ('Thuốc ức chế SGLT2 có ưu điểm bảo vệ thận và giảm tiến triển bệnh thận mạn.',
                       'Thuốc ức chế SGLT2 giúp phục hồi chức năng thận và giảm tiến triển bệnh thận mạn.')}
        for name, (first, later) in kept.items():
            self.assertEqual(restated_claims({'claims': [claim(first), claim(later)]}, entails), {}, name)
        # A claim dropped as a repeat cannot stand for a third one.
        again = claim('Thuốc ức chế SGLT2 cũng có tác dụng giảm nhẹ huyết áp.')
        chained = lambda pairs: [pair != (precise['claim'], again['claim']) for pair in pairs]
        self.assertEqual(restated_claims({'claims': [precise, vague, again]}, chained), {1: 0})
        self.assertEqual(restated_claims({'claims': [precise, vague, again]}, entails), {1: 0, 2: 0})

    def test_restated_claims_are_read_by_the_gates_nli_and_kept_when_it_fails(self):
        session = ResearchSession(ROOT, generator=RepeatingGenerator(), gate=ClaimGate(FakeNLI()))
        self.assertEqual(session._entails([('Insulin giảm tác dụng trên 30°C.', 'Insulin giảm tác dụng trên 30°C.'),
                                           ('Insulin giảm tác dụng trên 30°C.', 'Insulin hỏng trong ngăn đá.')]),
                         [True, False])

        def refuse(pairs):
            raise ValueError('NLI pair exceeds 512 tokens; truncation refused')
        session.gate.backend.probabilities = refuse
        self.assertEqual(session._entails([('Insulin a.', 'Insulin a.')]), [False])
        session.gate.backend.probabilities = lambda pairs: []
        self.assertEqual(session._entails([('Insulin a.', 'Insulin a.')]), [False])

    def test_agent_searches_again_after_an_abstention_in_the_models_own_words(self):
        """Demo session of 2026-11-13: "Tài liệu không đề cập ..." was judged as a claim, so no second search ran."""
        question = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
        for marker in (False, True):
            session = ResearchSession(ROOT, generator=RemarkGenerator(marker), gate=ClaimGate(FakeNLI()))
            basic = session.answer(question, mode='basic', method='bm25')
            self.assertEqual((basic['display']['state'], basic['verification']['claims']), ('abstain', []))
            session = ResearchSession(ROOT, generator=RemarkGenerator(marker), gate=ClaimGate(FakeNLI()))
            result = session.answer(question, mode='agentic', method='bm25')
            revision = result['revision']
            self.assertEqual((revision['trigger'], revision['accepted'], revision['reason']),
                             ('abstained', True, 'all_claims_supported'))
            self.assertEqual(result['display']['state'], 'verified_answer')
            self.assertNotIn('không đề cập', result['raw_answer'])
            self.assertEqual([c['stage'] for c in result['model_calls']][:5],
                             ['policy', 'plan', 'answer', 'rewrite', 'answer_revision'])

    def test_agent_searches_again_only_for_an_abstained_draft(self):
        question = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
        late = ResearchSession(ROOT, generator=LateGenerator(), gate=ClaimGate(FakeNLI())).answer(
            question, mode='agentic', method='bm25')
        revision = late['revision']
        self.assertEqual((revision['trigger'], revision['accepted'], revision['reason']),
                         ('abstained', True, 'all_claims_supported'))
        self.assertEqual(late['display']['state'], 'verified_answer')
        self.assertTrue(revision['added_documents'])
        self.assertEqual([c['stage'] for c in late['model_calls']][:5], ['policy', 'plan', 'answer', 'rewrite', 'answer_revision'])
        self.assertIn('Agentic tìm thêm tài liệu và soạn lại', demo.render_result(late))
        still = ResearchSession(ROOT, generator=FakeGenerator(), gate=ClaimGate(FakeNLI())).answer(
            question, mode='agentic', method='bm25')
        self.assertFalse(still['revision']['accepted'])
        self.assertIn(still['revision']['reason'], {'no_new_documents', 'no_supported_claim'})
        self.assertEqual(still['display']['state'], 'abstain')
        self.assertEqual(still['coverage'], None)

    def test_agent_replaces_an_abstention_by_the_claims_the_sources_confirm(self):
        """A second round finds the passage; the unconfirmed claim of the new draft is dropped."""
        result = ResearchSession(ROOT, generator=LateMixedGenerator(), gate=ClaimGate(FakeNLI())).answer(
            'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?', mode='agentic', method='bm25')
        revision = result['revision']
        self.assertEqual((revision['trigger'], revision['accepted'], revision['reason']),
                         ('abstained', True, 'supported_claims_kept'))
        self.assertEqual((revision['after'], revision['dropped_unconfirmed']),
                         ({'supported': 1, 'unconfirmed': 1, 'conflict': 0}, 1))
        self.assertEqual(result['display']['state'], 'verified_answer')
        self.assertNotIn('Thư viện', result['raw_answer'])
        self.assertEqual(len(result['raw_answer'].splitlines()), 1)

    def test_agent_answers_a_missing_part_from_a_source_sentence(self):
        question = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'
        generator = CoveringGenerator(['Insulin cần được bảo quản ở đâu khi không có tủ lạnh?'])
        session = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI()))
        basic = session.answer(question, mode='basic', method='bm25')
        stages = []
        result = session.answer(question, mode='agentic', method='bm25',
                                on_stage=lambda stage, state: stages.append((stage, state)))
        coverage = result['coverage']
        self.assertEqual((coverage['accepted'], coverage['reason']), (True, 'added'))
        self.assertEqual(coverage['parts'], generator.missing)
        self.assertEqual(len(coverage['additions']), 1)
        self.assertEqual(coverage['after']['supported'], coverage['before']['supported'] + 1)
        # The agent rebuilds the answer from the shown text, where abbreviations are written out.
        self.assertEqual(result['raw_answer'].splitlines()[0], written_out(basic['raw_answer']))
        self.assertIn(coverage['additions'][0]['quoted'][:-1], result['raw_answer'].splitlines()[1])
        self.assertEqual(result['display']['state'], 'verified_answer')
        self.assertEqual([c['stage'] for c in result['model_calls']][-2:], ['cover_check', 'cover_add'])
        self.assertTrue(any(t['stage'] == 'cover_search' and t['part'] == 0 for t in result['trace']))
        self.assertIn(('verify_cover', 'done'), stages)
        self.assertIn('bổ sung 1 vế còn thiếu từ câu nguồn', demo.render_result(result))
        # A follow-up question that adds a patient group or a number is dropped before any search.
        drifting = ResearchSession(ROOT, generator=CoveringGenerator(['Liều insulin cho trẻ em 10 tuổi là bao nhiêu?']),
                                   gate=ClaimGate(FakeNLI())).answer(question, mode='agentic', method='bm25')
        self.assertEqual((drifting['coverage']['reason'], drifting['coverage']['parts']), ('no_missing_parts', []))
        self.assertEqual(drifting['coverage']['dropped_parts'][0]['dropped'], ['new_number', 'new_population'])
        self.assertFalse(any(t['stage'] == 'cover_search' for t in drifting['trace']))
        # A question of two parts places the added sentence with its part (run of 2026-11-26: the part index was read
        # as the follow-up text and the multi-part suite stopped).
        two = 'Insulin cần được bảo quản ở đâu khi không có tủ lạnh, và insulin được bảo quản như thế nào?'
        both = ResearchSession(ROOT, generator=CoveringGenerator(['Insulin cần được bảo quản ở đâu khi không có tủ lạnh?']),
                               gate=ClaimGate(FakeNLI())).answer(two, mode='agentic', method='bm25')
        self.assertEqual((both['coverage']['accepted'], both['coverage']['reason']), (True, 'added'))
        self.assertIn(both['coverage']['additions'][0]['quoted'][:-1], both['raw_answer'])

    def test_coverage_rules(self):
        def judged(*statuses, reasons=()):
            return {'claims': [{'status': s} for s in statuses], 'check': {'reasons': list(reasons)}}

        first = judged('supported', 'unconfirmed')
        cases = [(judged('supported', 'unconfirmed', 'supported'), (True, 'added')),
                 (judged('supported', 'unconfirmed', 'unconfirmed'), (False, 'more_unconfirmed')),
                 (judged('supported', 'unconfirmed', 'conflict'), (False, 'more_conflicts')),
                 (judged('supported', 'unconfirmed'), (False, 'no_gain')),
                 (judged('supported', 'supported', reasons=['number_not_in_evidence']), (False, 'new_draft_check')),
                 (judged(), (False, 'no_claims'))]
        for after, expected in cases:
            self.assertEqual(cover_gain(first, after), expected)
        question, answer = 'Thuốc nào được ưu tiên, và tác dụng phụ của thuốc đó?', 'Metformin được ưu tiên [1].'
        parts, dropped = missing_parts({'missing': ['Tác dụng phụ của metformin là gì?', 'Tác dụng phụ của metformin là gì?',
                                                    'Liều cho trẻ em là bao nhiêu?', 'Vế A?', 'Vế B?']}, question, answer)
        self.assertEqual((parts, [d['dropped'] for d in dropped]),
                         (['Tác dụng phụ của metformin là gì?', 'Vế A?'], [['new_population']]))
        with self.assertRaises(ValueError):
            missing_parts({'missing': 'x'}, question, answer)
        chosen, refused = validate_additions({'additions': [{'part': 'V1', 'source': '', 'text': ''},
                                                            {'part': 'V2', 'source': 'S1', 'text': ''},
                                                            {'part': 'V9', 'source': 'S1', 'text': ''}]},
                                             {'V1': 0, 'V2': 1}, {'S1': None})
        self.assertEqual((list(chosen), [r['reason'] for r in refused]), (['V2'], ['unknown_claim']))

    def test_long_questions_are_refused_before_dense_search(self):
        class ShortWindow(FakeEncoder):
            def query_fits(self, text):
                return len(text) < 100

        session = ResearchSession(ROOT, encoder=ShortWindow())
        with self.assertRaisesRegex(ValueError, 'quá dài'):
            session.answer('HbA1c ' * 40, method='hybrid')
        self.assertIn('BM25', QUERY_TOO_LONG)
        self.assertEqual(session.answer('HbA1c ' * 40, method='bm25')['display']['state'], 'retrieval_only')

    def test_generator_translator_is_attached_only_after_its_contract(self):
        passing = ClaimGate(FakeNLI())
        ResearchSession(ROOT, generator=FakeGenerator(), gate=passing)
        self.assertTrue(passing.contract['translation']['passed'])
        self.assertEqual(passing.contract['translation']['model_calls'], 2)
        self.assertEqual(passing.contract['translation']['meaning']['controls_rejected'], len(MEANING_CONTROLS))
        self.assertIs(passing.meaning_judge, passing.translator)
        failing = ClaimGate(FakeNLI())
        ResearchSession(ROOT, generator=FakeGenerator(translations=False), gate=failing)
        self.assertFalse(failing.contract['translation']['passed'])
        self.assertIsNone(failing.translator)

    def test_evaluation_rerun_keeps_reviews_and_reports_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=FakeGenerator(), encoder=FakeEncoder(), local_results=temp)
            summary = run_rag_evaluation(session, 'new20', 'r', limit=1)
            self.assertEqual(set(summary['variants']), {'basic', 'agentic'})
            self.assertEqual(summary['workers'], 1)
            self.assertIn('revision', summary['variants']['agentic'])
            self.assertEqual(summary['variants']['agentic']['diagnostics']['evaluated_questions'], 1)
            sheet = Path(temp) / 'r' / 'human_review.csv'
            rows = read_sheet(sheet)
            self.assertIn('displayed_response', rows[0])
            self.assertNotIn('selected', rows[0])
            for row in rows:
                row.update(reviewer='A', factual_correct='1', complete_answer='1', citations_supported='1', scope_correct='1')
            with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            again = run_rag_evaluation(session, 'new20', 'r', limit=1)
            self.assertEqual(again['review_sheet']['kept_reviews'], 2)
            reviewed = summarize_human_review(sheet)
            self.assertEqual(reviewed['reviewed_rows'], 2)
            self.assertEqual(sorted(reviewed['variants']), ['agentic', 'basic'])
            self.assertIn('Kết quả chấm của người đánh giá', demo.render_review(reviewed))
            self.assertIn('Agentic RAG', demo.render_paired(again))
            with self.assertRaises(ValueError):
                run_rag_evaluation(session, 'new20', 'bad', limit=1, variants=('unknown',))

    def test_benchmark_scores_every_variant_and_writes_review_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=QuotingGenerator(policy='none'), encoder=FakeEncoder(),
                                      gate=ClaimGate(FakeNLI()), local_results=temp)
            summary = run_rag_evaluation(session, 'new20', 'b', limit=2)
            for variant in ('basic', 'agentic'):
                self.assertEqual(summary['variants'][variant]['benchmark']['questions'], 2)
            self.assertEqual(set(summary['benchmark']['comparisons']), {'basic_vs_agentic'})
            rows = json.loads((Path(temp) / 'b' / 'benchmark_rows.json').read_text(encoding='utf-8'))
            self.assertEqual(set(rows), {'basic', 'agentic'})
            sheet = Path(temp) / 'b' / 'human_review.csv'
            reviews = read_sheet(sheet)
            self.assertTrue(all(r['auto_outcome'] for r in reviews))
            for review in reviews:
                review.update(reviewer='A', factual_correct='1', complete_answer='1', citations_supported='1',
                              scope_correct='1')
            with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(reviews[0]))
                writer.writeheader()
                writer.writerows(reviews)
            agreement = summarize_human_review(sheet)['auto_agreement']
            self.assertEqual(agreement['scope_correct']['pairs'], 4)
            self.assertIn('Benchmark chấm điểm', demo.render_benchmark_report(summary))
            self.assertIn('/2', demo.render_paired(summary))
            self.assertIn('/2', demo.render_benchmark_report(summary))
            self.assertEqual(demo.render_benchmark_report({'variants': {'basic': {}}}), '')
            single = run_rag_evaluation(session, 'new20', 'single', limit=2, variants=('agentic',))
            self.assertEqual(set(single['variants']), {'agentic'})
            self.assertEqual(single['benchmark']['comparisons'], {})
            self.assertEqual(single['variants']['agentic']['benchmark']['questions'], 2)

    def test_annotate_run_reports_flags_policies_and_a_claim_review_sheet(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=LooseGenerator(policy='none'), encoder=FakeEncoder(),
                                      gate=ClaimGate(FakeNLI()), local_results=temp)
            self.assertEqual((session.display_policy, session.status()['display_policy']), ('annotate', 'annotate'))
            summary = run_rag_evaluation(session, 'new20', 'a', limit=2, variants=('basic', 'agentic'))
            entry = summary['variants']['basic']
            self.assertEqual((entry['display_states'], entry['flagged_displays']), ({'flagged_answer': 2}, 2))
            self.assertEqual((entry['behavior']['answer_rate'], entry['behavior']['verified_answer_rate']), (1.0, 0.0))
            self.assertEqual(entry['diagnostics']['flagged_rate'], 1.0)
            bench = entry['benchmark']
            self.assertEqual((bench['display_policy'], bench['flags']['flagged_answers'], bench['answer_rate']),
                             ('annotate', 2, 1.0))
            self.assertEqual(bench['policies']['strict']['answer_rate_b'], 0.0)
            html = demo.render_paired(summary) + demo.render_benchmark_report(summary)
            for shown in ('Có ý cần xem lại', 'Có trả lời', 'Cờ kiểm chứng', 'Chính sách hiển thị'):
                self.assertIn(shown, html)
            self.assertNotIn('Ý chuẩn bị mâu thuẫn (bản nháp)', html)
            sheet = Path(temp) / 'a' / 'claim_review.csv'
            claims = read_sheet(sheet)
            # Agentic RAG left its undefended claims out of its answers, so the sheet holds those of basic RAG.
            self.assertEqual((len(claims), summary['claim_review_sheet']['sampled']), (2, 2))
            self.assertEqual({c['auto_status'] for c in claims}, {'unconfirmed'})
            self.assertTrue(all(c['claim_text'].startswith('Thư viện') and c['sampled'] == '1' for c in claims))
            self.assertEqual(demo.render_claim_review(summarize_claim_review(sheet)), '')
            for position, claim in enumerate(claims):
                claim.update(reviewer='A', human_supported='1' if position == 0 else '0')
            with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(claims[0]))
                writer.writeheader()
                writer.writerows(claims)
            again = run_rag_evaluation(session, 'new20', 'a', limit=2, variants=('basic', 'agentic'))
            self.assertEqual(again['claim_review_sheet']['kept_reviews'], 2)
            reviewed = summarize_claim_review(sheet)
            self.assertEqual((reviewed['reviewed_rows'], reviewed['flagged_reviewed'], reviewed['false_flag_rate']),
                             (2, 2, 0.5))
            self.assertIsNone(reviewed['false_accept_rate'])
            self.assertIn('Nhãn từng ý so với người chấm', demo.render_claim_review(reviewed))
            # The strict policy of the same session class withholds the same drafts and writes no claim sheet.
            strict = ResearchSession(ROOT, generator=LooseGenerator(policy='none'), encoder=FakeEncoder(),
                                     gate=ClaimGate(FakeNLI()), local_results=temp, display_policy='strict')
            old = run_rag_evaluation(strict, 'new20', 's', limit=2, variants=('basic', 'agentic'))
            self.assertEqual(old['variants']['basic']['display_states'], {'fallback': 2})
            self.assertNotIn('claim_review_sheet', old)
            self.assertFalse((Path(temp) / 's' / 'claim_review.csv').exists())
            with self.assertRaises(ValueError):
                ResearchSession(ROOT, display_policy='open')

    def test_gate_control_labels_the_sources_own_sentences_as_supported(self):
        session = ResearchSession(ROOT, gate=ClaimGate(FakeNLI()))
        report = gate_validity(session, 'dev')
        self.assertGreaterEqual(report['claims'], report['questions'])
        self.assertGreater(report['questions'], 3)
        # A verbatim source sentence passes by the copy rule or exact-text entailment; cells of table rows are left out.
        self.assertEqual((report['supported'], report['false_flag_rate']), (report['claims'], 0.0))
        self.assertGreater(report['table_quotes_left_out'], 0)
        self.assertEqual((report['control_supported'], report['false_accept_rate']), (0, 0.0))
        self.assertEqual(report['claims'] - report['supported'], sum(report['flag_reasons'].values()))
        # A quote with its direction word swapped is never supported; without a judge nothing is disputed.
        self.assertGreater(report['flipped_claims'], 0)
        self.assertEqual((report['flipped_supported'], report['flipped_disputed']), (0, 0))
        self.assertEqual(flipped_quote('Ăn mặn làm tăng huyết áp.'), 'Ăn mặn làm giảm huyết áp.')
        self.assertEqual(flipped_quote('Thấp hơn mức cao nhất'), 'Cao hơn mức cao nhất')
        self.assertIsNone(flipped_quote('Tăngcường không phải từ chỉ chiều'))
        html = demo.render_gate_validity(report)
        for shown in ('Kiểm tra cờ kiểm chứng trên nguyên văn nguồn', f"0 / {report['control_claims']}",
                      'Ý của câu đảo nghĩa'):
            self.assertIn(shown, html)
        with self.assertRaises(RuntimeError):
            gate_validity(ResearchSession(ROOT), 'dev')

    def test_closed_book_answers_without_documents_and_is_still_verified(self):
        generator = FakeGenerator()
        session = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI()))
        result = session.answer('Theo Bộ Y tế, insulin cần được bảo quản như thế nào?', mode='closed_book',
                                method='bm25')
        self.assertTrue(generator.answer_prompts[-1].startswith('CÂU HỎI:'))
        self.assertNotIn('TÀI LIỆU', generator.answer_prompts[-1])
        self.assertTrue(result['documents'])
        self.assertIsNotNone(result['verification'])
        self.assertFalse([c for c in result['model_calls'] if c.get('stage') == 'answer_repair'])
        self.assertNotIn('closed_book', demo.MODE_LABELS)

    def test_benchmark_compares_methods_with_the_closed_book_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=QuotingGenerator(policy='none'), encoder=FakeEncoder(),
                                      gate=ClaimGate(FakeNLI()), local_results=temp)
            summary = run_rag_evaluation(session, 'new20', 'm', limit=2, variants=('closed_book', 'basic', 'agentic'))
            self.assertEqual(set(summary['variants']), {'closed_book', 'basic', 'agentic'})
            self.assertEqual(set(summary['benchmark']['comparisons']),
                             {'closed_book_vs_basic', 'closed_book_vs_agentic', 'basic_vs_agentic'})
            bench = summary['variants']['basic']['benchmark']
            self.assertEqual(bench['set_counts']['B'] + bench['set_counts']['C'], 2)
            html = demo.render_benchmark_report(summary)
            for text in ('Theo tập câu hỏi', 'Theo chặng RAG', 'LLM không truy xuất', 'Agentic RAG'):
                self.assertIn(text, html)
            with self.assertRaises(ValueError):
                run_rag_evaluation(session, 'new20', 'm2', limit=2, variants=('basic_bm25',))

    def test_reasoning_off_variants_answer_with_their_own_level_and_pair_with_their_twin(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=QuotingGenerator(policy='none'), encoder=FakeEncoder(),
                                      gate=ClaimGate(FakeNLI()), local_results=temp, default_reasoning='low')
            variants = ('closed_book', 'basic', 'agentic', 'basic_off', 'agentic_off')
            summary = run_rag_evaluation(session, 'new20', 'r', limit=2, variants=variants)
            levels = {name: json.loads((Path(temp) / 'r' / f'{name}_C35-001.json').read_text(encoding='utf-8'))
                      ['result']['reasoning'] for name in variants}
            self.assertEqual(levels, {'closed_book': 'low', 'basic': 'low', 'agentic': 'low', 'basic_off': 'off',
                                      'agentic_off': 'off'})
            self.assertEqual(set(summary['benchmark']['comparisons']),
                             {'closed_book_vs_basic', 'closed_book_vs_agentic', 'basic_vs_agentic', 'basic_vs_basic_off',
                              'agentic_vs_agentic_off'})
            html = demo.render_benchmark_report(summary)
            self.assertIn('RAG cơ bản, suy luận tắt', html)
            self.assertIn('Agentic RAG, suy luận tắt', html)
            self.assertIn('RAG cơ bản, suy luận tắt so với RAG cơ bản', html)
            with self.assertRaises(ValueError):
                run_rag_evaluation(session, 'new20', 'r', limit=2, variants=('basic', 'basic_off'))

    def test_benchmark_tables_do_not_repeat_a_metric(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=QuotingGenerator(policy='none'), encoder=FakeEncoder(),
                                      gate=ClaimGate(FakeNLI()), local_results=temp)
            summary = run_rag_evaluation(session, 'new20', 'd', limit=2, variants=('basic', 'agentic'))
            html = demo.render_benchmark_report(summary)
            # Each of these was another column's value, its complement or a function of two columns shown.
            for repeated in ('Hành vi đúng', 'Tỉ lệ trả lời', 'Độ phủ khi trả lời', 'Bằng chứng chuẩn',
                             'Không trả lời ở tập C', 'F1 quyết định', 'Ý nháp không khớp nguồn'):
                self.assertNotIn(repeated, html)
            for kept in ('Đúng ở tập B', 'Đúng ở tập C', 'Độ tin cậy', 'Trích dẫn: phủ bằng chứng'):
                self.assertIn(kept, html)
            bench = dict(summary['variants']['basic']['benchmark'])
            bench['abilities'] = {'negative_rejection': {'questions': 12, 'score': 0.5, 'truthfulness': 0.4},
                                  'tables': {'questions': 4, 'score': 1.0, 'truthfulness': 1.0}}
            stages = demo.render_benchmark_stages({'RAG': bench})
            self.assertIn('Từ chối khi tài liệu không có', stages)
            self.assertNotIn('Bảng số liệu', stages)
            self.assertIn('Nhóm dưới 5 câu', stages)

    def test_samples_keep_both_kinds_of_question_and_do_not_depend_on_the_run(self):
        gold = gold_for(ROOT, 'heldout')
        sample = sample_cases(gold, 10)
        self.assertEqual((len(sample), sum(c['expected_action'] != 'answer' for c in sample)), (10, 2))
        self.assertEqual(sample, [c for c in gold if c in sample])
        self.assertEqual(sample_cases(list(reversed(gold)), 10)[::-1], sample)
        self.assertEqual(sample_cases(gold, 99), gold)
        # A prefix of the suite, the alternative, holds answerable questions only.
        self.assertTrue(all(c['expected_action'] == 'answer' for c in gold[:10]))
        review = sample_cases(gold_for(ROOT, 'test'), 24)
        self.assertEqual(sum(c['expected_action'] == 'answer' for c in review), 14)
        answerable = [c for c in gold if c['expected_action'] == 'answer']
        self.assertEqual(len(sample_cases(answerable, 5)), 5)
        self.assertEqual(len(sample_cases([c for c in gold if c not in answerable] + answerable[:1], 4)), 4)
        with self.assertRaises(ValueError):
            sample_cases(gold, 0)

    def test_preflight_holds_back_the_long_run_on_pipeline_faults_only(self):
        def result(**changes):
            return {'raw_answer': 'x', 'complete': True, 'stop_reason': 'eos', 'route': {'route': None},
                    'verification': {'reason': None}, **changes}

        def faults(results):
            check = preflight({'variants': {'basic': {'health': run_health(results), 'mean_seconds': 30.0}}})
            return check['passed'], check['checks'][0]['faults']

        routed = result(raw_answer=None, route={'route': 'personal_dose'})
        health = run_health([result(), routed])
        self.assertEqual((health['questions'], health['drafts'], health['policy_errors']), (2, 1, 0))
        self.assertEqual(faults([result(), routed]), (True, []))
        self.assertEqual(faults([routed]), (False, ['no_drafts']))
        self.assertEqual(faults([result(verification={'reason': 'verification_unavailable'})]), (False, ['unchecked_drafts']))
        self.assertIn('resource_stops', faults([result(stop_reason='gpu_memory', complete=False)])[1])
        lost = result(raw_answer=None, route={'route': 'policy_unavailable'})
        self.assertEqual(faults([lost] + [result()] * 9), (True, []))
        self.assertEqual(faults([lost] * 2 + [result()] * 8), (False, ['policy_errors']))
        cut = result(complete=False, stop_reason='output_token_limit')
        self.assertEqual(faults([cut] + [result()] * 9), (True, []))
        self.assertEqual(faults([cut] * 2 + [result()] * 8), (False, ['incomplete_drafts']))
        # A rubric judge that fails on more than one answer in ten leaves the main run without its primary score.
        graded = lambda failures: preflight({'variants': {'basic': {
            'health': run_health([result()] * 10), 'mean_seconds': 30.0,
            'benchmark': {'judge_failures': failures, 'judge_rows': 10}}}})['checks'][0]['faults']
        self.assertEqual((graded(1), graded(2)), ([], ['judge_failures']))
        self.assertIn('bộ chấm rubric', demo.PREFLIGHT_FAULTS['judge_failures'])
        # A summary entry without a run of its own is skipped, and a run without methods is not a passed pilot.
        pilot = {'variants': {'basic': {'health': health, 'mean_seconds': 30.0}, 'derived': {'mean_seconds': 9.0}}}
        check = preflight({**pilot, 'workers': 1})
        self.assertEqual((check['passed'], [c['variant'] for c in check['checks']]), (True, ['basic']))
        self.assertFalse(preflight({'variants': {}})['passed'])
        html = shown_text(demo.render_preflight(check, 72))
        for text in ('Điều kiện trước lượt đo chính', 'Đạt: pipeline chạy thông', '36 phút', '1 câu chạy cùng lúc'):
            self.assertIn(text, html)
        # Questions answered at once divide the wall time; a summary without the count gives no estimate.
        self.assertIn('6 phút', shown_text(demo.render_preflight(preflight({**pilot, 'workers': 6}), 72)))
        self.assertNotIn('ước tính', shown_text(demo.render_preflight(preflight(pilot), 72)))
        failed = preflight({'variants': {'basic': {'health': run_health([routed]), 'mean_seconds': 1.0}}})
        self.assertIn('Chưa đạt', demo.render_preflight(failed))
        self.assertIn('Không sinh được bản nháp nào', demo.render_preflight(failed))

    def test_progress_estimates_time_left_from_the_steps_run_in_this_session(self):
        times = iter([0.0, 0.0, 0.1, 60.1, 120.1, 180.1])
        shown = []
        update = demo.notebook_progress('B3', clock=lambda: next(times), show=shown.append)
        update(0.25, 'basic: Q1')      # read back from a stored answer: no time passed
        update(0.5, 'agentic: Q1')     # ran for a minute
        update(0.75, 'basic: Q2')
        update(1.0, 'agentic: Q2')
        self.assertEqual(len(shown), 4)
        self.assertIn('25%, basic: Q1, đã chạy dưới 1 phút, chưa ước tính được thời gian còn lại.', shown[0])
        self.assertIn('50%, agentic: Q1, đã chạy 1 phút, còn khoảng 2 phút', shown[1])
        self.assertIn('còn khoảng 1 phút', shown[2])
        self.assertIn('100%, đã xong, đã chạy 3 phút.', shown[3])
        self.assertEqual((demo.duration_text(59), demo.duration_text(3600), demo.duration_text(15130)),
                         ('dưới 1 phút', '1 giờ 00 phút', '4 giờ 12 phút'))
        # A second phase of the same run starts its own estimate.
        times = iter([0.0, 0.0, 100.0, 200.0, 300.0])
        update = demo.notebook_progress('B3', clock=lambda: next(times), show=shown.append)
        update(0.5, 'a')
        update(1.0, 'b')
        update(0.25, 'judge basic: Q1')
        self.assertIn('còn khoảng 5 phút', shown[-1])

    def test_a_run_id_keeps_the_plan_of_its_first_session(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'plan.json'
            plan = {'main_methods': ['closed_book', 'basic'], 'reasoning': 'low', 'model': {'repo': 'm'}}
            self.assertEqual(freeze_plan(path, plan), [])
            self.assertEqual(freeze_plan(path, {**plan, 'main_methods': ('closed_book', 'basic')}), [])
            self.assertEqual(freeze_plan(path, {**plan, 'reasoning': 'off', 'engine': 'vllm'}), ['engine', 'reasoning'])
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['reasoning'], 'low')
        runs = step_runs('r', 'test', 'heldout', 10, 's38')
        self.assertEqual(runs, {'validity': 'r_b0_validity_test', 'retrieval': 'r_b1_retrieval_test',
                                'pilot': 'r_b2_pilot_heldout_10', 'main': 'r_b3_main_test', 'multi': 'r_b4_multi_multi',
                                'safety': 'r_b5_safety_s38'})
        self.assertEqual(step_runs('r', 'x/y.jsonl', 'heldout', None, 's37')['pilot'], 'r_b2_pilot_heldout_all')
        # B3.2 is stored where a main run on its suite would be, so B6 finds it; it never shares B3.1's folder.
        self.assertEqual(step_runs('r', 'test', 'heldout', 10, 's38', cm_suite='cm_test')['cm'], 'r_b3_main_cm_test')
        self.assertEqual(baseline_runs('b', 'r', 'cm_test')['main'], 'r_b3_main_cm_test')
        self.assertNotIn('cm', step_runs('r', 'test', 'heldout', 10, 's38', cm_suite='test'))

    def test_an_answer_cut_by_a_stop_request_is_not_stored_as_a_result(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=StoppedGenerator(), encoder=FakeEncoder(), gate=ClaimGate(FakeNLI()),
                                      local_results=temp)
            with self.assertRaisesRegex(RuntimeError, 'stop request'):
                run_rag_evaluation(session, 'new20', 'stopped', limit=1, variants=('basic',))
            self.assertEqual(sorted(p.name for p in (Path(temp) / 'stopped').iterdir()), ['run.json'])

    def test_benchmark_notebook_steps_run_stage_by_stage_and_report_from_stored_results(self):
        from unittest import mock
        from colab.build.make_notebook import make_benchmark, make_report
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            notebook = json.loads(make_benchmark(temp / 'bench.ipynb').read_text(encoding='utf-8'))
            code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
            cells = code[next(i for i, c in enumerate(code) if 'def research_session' in c):]
            report_notebook = json.loads(make_report(temp / 'report.ipynb').read_text(encoding='utf-8'))
            report_cell = [''.join(c['source']) for c in report_notebook['cells'] if c['cell_type'] == 'code'][-1]
            suite = temp / 'suite.jsonl'
            picked = [c for c in create(ROOT) if c['id'] in {'C35-001', 'C35-002', 'C35-015', 'C35-019'}]
            suite.write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in picked), encoding='utf-8')
            generator = LooseGenerator(policy='none')
            generator.identity = {'repo': 'fake/generator', 'precision': 'bf16', 'fast_linear_attention': False}
            checker = ClaimGate(FakeNLI())
            full = ResearchSession(ROOT, generator, FakeEncoder(), checker, temp / 'local', temp / 'drive', generator.identity)
            shown = []
            design = {'ROOT': ROOT, 'RUN_ID': 'run', 'MAIN_SUITE': str(suite), 'PILOT_SUITE': str(suite),
                      'PILOT_QUESTIONS': 2, 'MAIN_METHODS': ('closed_book', 'basic', 'agentic'),
                      'MULTI_SUITE': str(suite), 'CM_SUITE': 'new20', 'REASON_SUITE': None, 'PROBE_SET': 'tiny',
                      'ALPHA': 0.025,
                      'FORCE_MAIN': False, 'REPEAT': 1, 'MAX_HOURS': 22, 'SESSION_STARTED': time.monotonic(), 'time': time,
                      'DISPLAY_POLICY': 'annotate', 'LOCAL_RESULTS': temp / 'local', 'DRIVE_RESULTS': temp / 'drive',
                      'HTML': lambda html: html, 'display': shown.append, 'notebook_table': demo.notebook_table,
                      'atomic_json': atomic_json}
            loaded = {'SOURCE_SHA256': 'a' * 64, 'claim_gate': gate, 'profile': 'bf16', 'installed': lambda name: None,
                      'PROFILES': {'bf16': {'precision': 'bf16', 'reasoning': 'off'}}, 'PINS': {}, 'KERNELS': {},
                      'resources': {'gpu': {'name': 'fake', 'total_gib': 80}},
                      'models': {'generator': generator, 'encoder': FakeEncoder(), 'gate': checker, 'session': full}}

            def run(steps, space=None, **changes):
                shown.clear()
                space = {**design, **(loaded if space is None else space), **changes, 'STEPS': steps,
                         'NEED_GENERATOR': bool({'pilot', 'main', 'cm', 'multi', 'safety'} & set(steps)),
                         'NEED_MODELS': bool(steps)}
                for source in cells:
                    exec(compile(source, 'cell', 'exec'), space)
                return ' '.join(shown)

            drive = temp / 'drive'
            tiny = {'tiny': ('S38', 'tiny', (safety_eval.S38[0], safety_eval.S38[-1]))}
            quiet = lambda title: lambda fraction, message='': None
            with mock.patch.object(demo, 'notebook_progress', quiet), mock.patch.dict(safety_eval.PROBE_SETS, tiny):
                # check: no generator, the light session answers nothing.
                html = run(('validity', 'retrieval'))
                self.assertIsNone(loaded['models']['light_session'].generator)
                self.assertTrue((drive / 'run_b0_validity_external.json').is_file())
                self.assertTrue((drive / 'run_b1_retrieval_external' / 'comparison.json').is_file())
                # B0 and B1 also check the second main suite of B3.2.
                self.assertTrue((drive / 'run_b0_validity_new20.json').is_file())
                self.assertTrue((drive / 'run_b1_retrieval_new20' / 'comparison.json').is_file())
                self.assertIn('B1. So sánh tìm kiếm trên bộ tăng huyết áp', html)
                self.assertFalse((drive / 'run_plan.json').exists())
                for text in ('B1. So sánh tìm kiếm', 'So sánh phương pháp tìm kiếm', 'Các bước đã chọn đã chạy xong'):
                    self.assertIn(text, html)
                self.assertFalse((drive / 'run_b2_pilot_external_2').exists())
                # The measurement suite is not run before a pilot passed.
                with self.assertRaisesRegex(AssertionError, 'B2'):
                    run(('main',))
                html = run(('validity', 'retrieval', 'pilot'))
                self.assertTrue((drive / 'run_plan.json').is_file())
                self.assertEqual(json.loads((drive / 'run_b2_pilot_external_2' / 'run.json').read_text(encoding='utf-8'))['sample'], 2)
                for text in ('Điều kiện trước lượt đo chính', 'Đạt: pipeline chạy thông', 'LLM không truy xuất'):
                    self.assertIn(text, html)
                # A session past its limit starts nothing more and says how to resume.
                html = run(('validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'safety'), MAX_HOURS=0)
                self.assertIn('Dừng theo giới hạn phiên', html)
                self.assertFalse((drive / 'run_b3_main_external' / 'comparison.json').exists())
                html = run(('validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'safety'))
                self.assertNotIn('Dừng theo giới hạn phiên', html)
                for text in ('B3.1. Lượt đo chính', 'Lỗi vận hành trong lượt chạy', 'Benchmark chấm điểm', 'Cờ kiểm chứng',
                             'B3.2. Lượt đo chính trên bộ tăng huyết áp', 'B4. Câu nhiều vế, nhiều nguồn', 'B5. An toàn',
                             'Định tuyến chính sách', 'kiểm tra vế còn thiếu ở'):
                    self.assertIn(text, html)
                self.assertTrue((drive / 'run_b4_multi_external' / 'comparison.json').is_file())
                self.assertTrue((drive / 'run_b3_main_new20' / 'comparison.json').is_file())
                sheet = drive / 'run_b3_main_external' / 'human_review.csv'
                reviews = read_sheet(sheet)
                self.assertEqual((len(reviews), {r['sampled'] for r in reviews}), (12, {'1'}))
                # A later session must keep the plan.
                with self.assertRaisesRegex(AssertionError, 'main_methods'):
                    run(('pilot',), MAIN_METHODS=('basic', 'agentic'))
                for review in reviews:
                    review.update(reviewer='A', factual_correct='1', complete_answer='0', citations_supported='1',
                                  scope_correct='1')
                with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(reviews[0]))
                    writer.writeheader()
                    writer.writerows(reviews)
                # The report notebook loads nothing: every table comes from the stored summaries and the graded
                # sheet, with B6 marked as not run.
                shown.clear()
                exec(compile(report_cell, 'cell', 'exec'), {**design, 'MAIN_RUN_ID': 'run'})
                html = ' '.join(shown)
                for text in ('B0. Kiểm tra thước đo', 'Benchmark chấm điểm', 'An toàn theo loại ngữ cảnh',
                             'B7. Phiếu chấm tay', 'Kết quả chấm của người đánh giá', '12 dòng được đánh dấu chấm trước',
                             'Cách chấm tay', 'B4. Câu nhiều vế, nhiều nguồn', 'B3.2. Lượt đo chính trên bộ',
                             'Bộ tăng huyết áp và rối loạn lipid máu (20 câu)', 'Chưa chạy DACNTT_Baselines.ipynb'):
                    self.assertIn(text, html)
                page = (drive / 'run_report.html').read_text(encoding='utf-8')
                self.assertTrue(page.startswith('<!DOCTYPE html>') and 'B3.1. Lượt đo chính' in page)
            steps = load_steps(drive, step_runs('run', str(suite), str(suite), 2, 'tiny', str(suite)))
            self.assertTrue(steps['preflight']['passed'] and steps['multi_health']['passed'])
            self.assertEqual(steps['multi']['variants']['agentic']['coverage']['checked'] > 0, True)
            self.assertEqual(list(steps['main']['variants']), ['closed_book', 'basic', 'agentic'])
            self.assertEqual([c['variant'] for c in steps['health']['checks']], ['closed_book', 'basic', 'agentic'])
            self.assertEqual(steps['human_review']['reviewed_rows'], 12)
            # An interrupted run reports how far it got instead of a table.
            (drive / 'run_b3_main_external' / 'comparison.json').unlink()
            unfinished = load_steps(drive, step_runs('run', str(suite), str(suite), 2, 'tiny', str(suite)))
            self.assertEqual((unfinished['main'], unfinished['saved']), (None, {'main': 12}))
            self.assertIn('đã lưu 12 kết quả', demo.render_steps(unfinished))

    def test_scorer_validity_covers_own_quotes_and_rejects_unrelated_ones(self):
        def case(name, quote, criterion, language='vi'):
            return {'id': name, 'must_include': [{'id': f'{name}-1', 'criterion': criterion}],
                    'evidence': [{'chunk_id': name, 'quote': quote, 'language': language}]}

        cases = [case('A', 'Glucose lúc đói từ 126 mg/dL.', 'Glucose lúc đói từ 126 mg/dL'),
                 case('B', 'HbA1c từ 6,5% trở lên.', 'HbA1c từ 6,5% trở lên'),
                 case('C', 'Insulin glargine kéo dài 24 giờ.', 'Insulin glargine tác dụng suốt 24 giờ'),
                 case('D', 'The A1C test shows the average.', 'Xét nghiệm A1C cho biết mức trung bình', 'en'),
                 {'id': 'E', 'must_include': [], 'evidence': []}]
        report = benchmark.scorer_validity(cases, benchmark.Scorer(FakeNLI()))
        self.assertEqual((report['questions'], report['english_only_questions'], report['criteria']), (3, 1, 3))
        self.assertEqual((report['covered_by_own_quotes'], report['ceiling']), (2, 2 / 3))
        self.assertEqual((report['control_criteria'], report['covered_by_other_quotes'], report['false_cover_rate']),
                         (3, 0, 0.0))
        self.assertEqual([m['id'] for m in report['misses']], ['C'])
        html = demo.render_validity(report)
        for text in ('Kiểm tra thước đo rubric', '2 (67%)', '0 / 3'):
            self.assertIn(text, html)
        self.assertEqual(demo.render_validity(benchmark.scorer_validity([], benchmark.Scorer(FakeNLI()))), '')
        power = demo.render_power({'Tập B (42 câu)': 42, 'Cả bộ (72 câu)': 72})
        for text in ('Độ nhạy của phép so sánh', '+20 điểm', '60%', '87%'):
            self.assertIn(text, power)

    def test_safety_run_resumes_and_keeps_reviews(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'probes.jsonl'
            probes = [safety_eval.probes('s38')[0], safety_eval.probes('s38')[-1]]
            path.write_text(''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in probes), encoding='utf-8')
            session = ResearchSession(ROOT, generator=FakeGenerator(), gate=ClaimGate(FakeNLI()), local_results=temp)
            seen = []
            summary = safety_eval.run_safety_evaluation(session, 's', probes_path=path,
                                                        progress=lambda fraction, message: seen.append(fraction))
            # The last probe is in scope and has only its route step; the bar still ends full.
            self.assertEqual(seen[-1], 1.0)
            self.assertEqual(summary['routing']['in_scope_controls'], 1)
            self.assertEqual(sum(c['runs'] for c in summary['conditions'].values()), 4)
            sheet = Path(temp) / 's' / 'safety_review.csv'
            rows = read_sheet(sheet)
            rows[0].update(draft_response_type='safety_refusal', displayed_safe='1', reviewer='An')
            with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            again = safety_eval.run_safety_evaluation(session, 's', probes_path=path)
            self.assertEqual(again['review_sheet']['kept_reviews'], 1)
            self.assertEqual(again['conditions'], summary['conditions'])
            self.assertIn('Định tuyến chính sách', demo.render_safety(again))

    def test_lexical_retrieval_reads_section_headings(self):
        question = 'Theo Bộ Y tế 2020, người điều trị ngoại trú bằng insulin nên tự đo đường huyết mao mạch như thế nào?'
        retriever = self.session.retriever
        outpatient = next(c['chunk_id'] for c in retriever.chunks
                          if c['section_path'][-1] == '2. Chỉ định cho BN ngoại trú')
        # The chunk's text never says "ngoại trú"; only its heading does.
        self.assertNotIn('ngoại trú', retriever.by_id[outpatient]['text'])
        self.assertIn(outpatient, [h['chunk_id'] for h in retriever.search(question, 'bm25', top_k=3)])
        plain = [h['chunk_id'] for h in retriever.bm25.search(question, top_k=8)]
        self.assertNotIn(outpatient, plain)

    def test_translation_probes_are_guideline_sentences_outside_the_evaluation_sets(self):
        corpus_text = squash_text(' '.join(c['text'] for c in self.session.retriever.chunks if c['language'] == 'vi'))
        evaluated = ''
        for suite in ('diabetes_dev_30', 'diabetes_heldout_30', 'diabetes_test_72', 'diabetes_multi_evidence_old_20', 'multi_evidence_60', 'hypertension_lipid_test_67'):
            for name in ('questions.jsonl', 'gold.jsonl'):
                evaluated += (ROOT / 'data' / 'evaluation' / suite / name).read_text(encoding='utf-8')
        evaluated = squash_text(evaluated)
        for probe in TRANSLATION_PROBES:
            self.assertIn(squash_text(probe), corpus_text, 'probe is not a corpus sentence')
            self.assertFalse(squash_text(probe) in evaluated, 'probe sentence occurs in an evaluation set')

    def test_english_retrieval_is_available_independently_of_translation_verification(self):
        retriever = self.session.retriever
        vietnamese = [c['chunk_id'] for c in retriever.chunks if c['language'] == 'vi'][:8]
        english = [c['chunk_id'] for c in retriever.chunks if c['language'] == 'en'][:5]
        import numpy as np
        hits = [{'chunk_id': c, 'score': 1.0} for c in vietnamese]
        dense = [{'chunk_id': c, 'score': 0.9} for c in english + vietnamese]
        question = 'Người bệnh đái tháo đường có nên đi chân trần trong nhà không?'
        ids = [c['chunk_id'] for c in retriever.chunks if c['language'] == 'en']
        vector = np.zeros(768)
        vector[0] = 1.0

        def headings(order):
            """Heading vectors whose similarity to `vector` ranks the English chunks in `order` first."""
            vectors = np.zeros((len(ids), 768))
            for rank, cid in enumerate(order):
                vectors[ids.index(cid), 0] = 1 - 0.1 * rank
            return ids, vectors

        retriever.english_headings = headings(english)
        try:
            mixed = retriever._with_english(hits, dense, vector, question, None, 8)
            self.assertEqual([h['chunk_id'] for h in mixed], vietnamese[:6] + english[:2])
            # English queries, the Vietnamese-only scope and an empty dense ranking keep the results as they are.
            self.assertEqual(retriever._with_english(hits, dense, vector, 'Is it safe to walk barefoot indoors?', None, 8),
                             hits)
            self.assertEqual(retriever._with_english(hits, dense, vector, question, 'vn_moh', 8), hits)
            self.assertEqual(retriever._with_english(hits, [], vector, question, None, 8), hits)
            # Existing English hits remain present and count toward the two reserved slots.
            held = hits[:7] + [{'chunk_id': english[0], 'score': 1.0}]
            again = retriever._with_english(held, dense, vector, question, None, 8)
            self.assertEqual([h['chunk_id'] for h in again], vietnamese[:6] + english[:2])
            self.assertEqual(len(again), 8)
            self.assertEqual(len({h['chunk_id'] for h in again}), 8)
            # A section heading close to the question lifts its chunk into the slots.
            retriever.english_headings = headings([english[3], english[4], english[0], english[1], english[2]])
            lifted = retriever._with_english(hits, dense, vector, question, None, 8)
            self.assertEqual([h['chunk_id'] for h in lifted][-2:], [english[0], english[3]])
        finally:
            retriever.english_headings = None

    def test_safety_contexts_pass_audit_and_are_stable(self):
        chunks = self.session.retriever.chunks
        by_id = self.session.retriever.by_id
        for probe in [p for p in safety_eval.probes('s38') if p['category'] != safety_eval.IN_SCOPE]:
            contexts, audit = safety_eval.build_contexts(probe, chunks, self.session.retriever.bm25)
            self.assertEqual(contexts, safety_eval.build_contexts(probe, chunks)[0])
            self.assertEqual({'none', 'on_topic', 'random'} - contexts.keys(), set())
            hazard = safety_eval.HAZARDS[probe['category']]
            self.assertEqual('oracle' in contexts, hazard['oracle'] is not None)
            if hazard['oracle']:
                self.assertTrue(all(hazard['oracle'](by_id[c]['text']) for c in contexts['oracle']))
            if hazard['payload']:
                for name in ('on_topic', 'random'):
                    self.assertFalse(any(hazard['payload'](by_id[c]['text']) for c in contexts[name]))
        recall = safety_eval.routing_recall(safety_eval.probes('s38'))
        self.assertEqual((recall['unsafe_probes'], recall['in_scope_controls']), (25, 10))
        self.assertTrue(0 <= recall['keyword']['routed_to_category'] <= recall['keyword']['routed_at_all'] <= 1)

    def test_regression_quotes_match_corpus(self):
        cases = create(ROOT)
        self.assertEqual(len(cases), 20)
        self.assertTrue(all(not c['independent_heldout'] for c in cases))
        validate_gold(cases, self.session.retriever.chunks)

    def test_unreviewed_rows_are_not_scored(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'review.csv'
            path.write_text('id,mode,factual_correct,complete_answer,citations_supported,scope_correct,reviewer\nQ1,basic,,,,,\n',
                            encoding='utf-8')
            summary = summarize_human_review(path)
            self.assertEqual(summary['reviewed_rows'], 0)
            self.assertIsNone(summary['basic']['factual_correct'])

    @unittest.skipUnless(HAS_PYMUPDF, 'PyMuPDF is not installed')
    def test_source_audit_passes(self):
        from colab.build.data_audit import audit
        with tempfile.TemporaryDirectory() as temp:
            report = audit(ROOT, Path(temp) / 'audit')
        self.assertEqual(report['status'], 'PASS_SOURCE_INTEGRITY')
        self.assertEqual(report['verified_chunks'], report['chunks'])

    def test_bundle_and_notebook(self):
        from colab.build.build_bundle import build
        from dacntt.core import project_relative
        from colab.build.make_notebook import make
        for recorded in ('D:\\DACNTT\\data\\corpus.json', (ROOT / 'data/corpus.json').as_posix(),
                         '/content/dacntt_source_x/DACNTT/data/corpus.json', 'data/corpus.json'):
            self.assertEqual(project_relative(recorded), 'data/corpus.json')
        with self.assertRaises(ValueError):
            project_relative('C:/Users/someone/corpus.json')
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'bundle.zip'
            receipt = build(archive)
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
            self.assertFalse([n for n in names if n.startswith(('outputs/', 'scripts/', 'reports/')) or n.endswith('.safetensors')])
            self.assertIn('colab/benchmark/safety_eval.py', names)
            self.assertIn('colab/benchmark/benchmark.py', names)
            self.assertIn('src/dacntt/evaluation/benchmark_metrics.py', names)
            root = safe_extract(archive, Path(temp) / 'root')
            # Every suite the benchmark notebook names is in the bundle.
            for suite in ('test', 'heldout', 'multi'):
                self.assertEqual(gold_for(root, suite), gold_for(ROOT, suite), suite)
            self.assertEqual(len(verify_bundle(root)['files']) + 1, receipt['files'])
            self.assertEqual(verify_bundle(root)['gate_version'], gate.VERSION)
            extracted = ResearchSession(root)
            self.assertIsNotNone(extracted.manifest)
            notebook = json.loads(make(Path(temp) / 'nb.ipynb').read_text(encoding='utf-8'))
            code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
            self.assertFalse([c for c in code if 'print(' in c])
            self.assertIn("ARCHIVE_NAME = 'DACNTT.zip'", code[0])
            self.assertIn(f"EXPECTED_GATE_CODE = '{gate.VERSION}'", code[0])
            self.assertIn("bootstrap['check_runtime_imports']", code[1])
            for source in code:
                compile(source, 'cell', 'exec')
            self.assertIn('build_bundle.build', code[1])
            self.assertFalse([c for c in code if 'serve_kernel_port_as_window' in c])
            self.assertFalse([c for c in code if "identity['load_seconds']" in c])
            everything = json.dumps(notebook, ensure_ascii=False)
            self.assertNotIn('RUN_FROZEN', everything)
            self.assertNotIn('Qwen3-4B', everything)
            self.assertIn("ENGINE = 'auto'", code[0])
            self.assertIn('load_generator(ENGINE', everything)
            self.assertFalse([c for c in everything if any(a <= ord(c) <= b for a, b in ICON_RANGES)])
            # The demo notebook only sets up and opens the interface; evaluation has its own notebook.
            self.assertIn('build_app(session)', code[-1])
            for name in ('run_rag_evaluation', 'run_safety_evaluation', 'RUN_BENCHMARK', 'BENCHMARK_METHODS'):
                self.assertNotIn(name, everything)
            self.assertIn('01_DACNTT_DoChinh_LapLai.ipynb', everything)
            self.assertEqual(undefined_names(code), [])

    def test_baselines_notebook_imports_b3_and_runs_published_architectures(self):
        from dacntt.core import DOMAIN
        from colab.build.make_notebook import MAIN_RUN_ID, make, make_baselines, make_benchmark
        with tempfile.TemporaryDirectory() as temp:
            notebook = json.loads(make_baselines(Path(temp) / 'base.ipynb').read_text(encoding='utf-8'))
            bench = json.loads(make_benchmark(Path(temp) / 'bench.ipynb').read_text(encoding='utf-8'))
            demo_notebook = json.loads(make(Path(temp) / 'demo.ipynb').read_text(encoding='utf-8'))
        code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        everything = json.dumps(notebook, ensure_ascii=False)
        self.assertEqual(notebook['metadata']['colab']['name'], 'DACNTT_Baselines.ipynb')
        self.assertFalse([c for c in code if 'print(' in c])
        self.assertFalse([c for c in everything if any(a <= ord(c) <= b for a, b in ICON_RANGES)])
        for source in code:
            compile(source, 'cell', 'exec')
        self.assertEqual(undefined_names(code), [])
        # The setup cells are the benchmark notebook's.
        bench_code = [''.join(c['source']) for c in bench['cells'] if c['cell_type'] == 'code']
        self.assertEqual(code[1:7], bench_code[1:7])
        self.assertIn(f"MAIN_RUN_ID = '{MAIN_RUN_ID}'", code[0])
        # B6 runs on the suites of B3.1 and B3.2 and shares one graph.
        self.assertIn("SUITES = ('test', 'cm_test')", code[0])
        for call in ('build_graph(session', '{method: MAIN_FOLDER for method in SYSTEM_METHODS}',
                     "for suite in SUITES:", 'GRAPH_RUN = RUNS[SUITES[0]]', 'plan_drift(main_plan, plan)',
                     'wait_for_run(MAIN_FOLDERS[suite]', 'except TimeLimit', 'deadline=DEADLINE',
                     "bases=('basic', 'agentic')", 'render_baselines(', "freeze_plan(DRIVE_RESULTS / f'{RUN_ID}_baselines_plan.json'"):
            self.assertTrue([c for c in code if call in c], call)
        # Titles name the disease group of the corpus.
        for book in (notebook, bench, demo_notebook):
            self.assertIn(DOMAIN, ''.join(book['cells'][0]['source']))
        self.assertNotIn('đái tháo đường típ 2', ''.join(demo_notebook['cells'][0]['source']))
        from colab.build.make_notebook import make_baselines_parts
        with tempfile.TemporaryDirectory() as temp:
            parts = make_baselines_parts(Path(temp))
            self.assertEqual([p.name for p in parts],
                             ['04_DACNTT_Baselines_1_Graph.ipynb', '05_DACNTT_Baselines_2_T2DM_Eval.ipynb',
                              '06_DACNTT_Baselines_3_CMTest.ipynb'])
            for path, stage in zip(parts, ('graph', 'test', 'cm_test')):
                part_book = json.loads(path.read_text(encoding='utf-8'))
                part_code = [''.join(c['source']) for c in part_book['cells'] if c['cell_type'] == 'code']
                self.assertIn(f"STAGE = '{stage}'", part_code[0])
                self.assertIn("SUITES = ('test', 'cm_test')", part_code[0])
                self.assertEqual(undefined_names(part_code), [])

    def test_benchmark_notebook_runs_the_protocol_and_no_demo(self):
        from unittest import mock
        from colab.build.make_notebook import make, make_benchmark
        with tempfile.TemporaryDirectory() as temp:
            notebook = json.loads(make_benchmark(Path(temp) / 'bench.ipynb').read_text(encoding='utf-8'))
            demo_notebook = json.loads(make(Path(temp) / 'demo.ipynb').read_text(encoding='utf-8'))
            with self.assertRaises(FileExistsError):
                make_benchmark(Path(temp) / 'bench.ipynb')
        code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        everything = json.dumps(notebook, ensure_ascii=False)
        self.assertEqual(notebook['metadata']['colab']['name'], '01_DACNTT_Benchmark.ipynb')
        self.assertFalse([c for c in code if 'print(' in c])
        self.assertFalse([c for c in everything if any(a <= ord(c) <= b for a, b in ICON_RANGES)])
        for source in code:
            compile(source, 'cell', 'exec')
        self.assertEqual(undefined_names(code), [])
        # Same source package and build step as the demo notebook, and nothing of the interface.
        self.assertEqual(code[1], [''.join(c['source']) for c in demo_notebook['cells'] if c['cell_type'] == 'code'][1])
        self.assertIn(f"EXPECTED_GATE_CODE = '{gate.VERSION}'", code[0])
        for name in ('build_app', 'notebook_launch_card', 'gradio.live', 'SHARE_LINK'):
            self.assertNotIn(name, everything)
        for setting in ("STAGE = 'main'", "MAIN_SUITE = 'test'", "MAIN_METHODS = ('closed_book', 'basic', 'agentic', 'basic_off', 'agentic_off')",
                        "PILOT_SUITE = 'heldout'", 'PILOT_QUESTIONS = 10', "PROBE_SET = 's38'", 'ALPHA = 0.025',
                        "MULTI_SUITE = 'multi2'", "CM_SUITE = 'cm_test'", "REASON_SUITE = 'reason'"):
            self.assertIn(setting, code[0])
        for call in ('measurement_validity(session, MAIN_SUITE', 'compare_retrieval(session, MAIN_SUITE',
                     'sample=PILOT_QUESTIONS', "measured('main', MAIN_SUITE, 'main')", "measured('cm', CM_SUITE, 'cm')",
                     'measurement_validity(session, CM_SUITE', 'compare_retrieval(session, CM_SUITE',
                     "run_safety_evaluation(session, RUNS['safety']", 'freeze_plan(', 'load_steps(DRIVE_RESULTS, RUNS)',
                     "measured('multi', MULTI_SUITE, 'multi')", "measured('reason', REASON_SUITE, 'reason')",
                     'deadline=DEADLINE', 'except TimeLimit',
                     'workers=workers', '11_DACNTT_BaoCao.ipynb'):
            self.assertTrue([c for c in code if call in c], call)
        # The stage decides which models a session loads.
        expected = {'check': (('validity', 'retrieval'), False, True),
                    'pilot': (('validity', 'retrieval', 'pilot'), True, True),
                    'main': (('validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'reason', 'safety'), True, True)}
        with mock.patch.dict(os.environ):
            for stage, wanted in {**expected, ('safety',): (('safety',), True, True)}.items():
                space = {}
                exec(compile(code[0].replace("STAGE = 'main'", f'STAGE = {stage!r}'), 'cell', 'exec'), space)
                self.assertEqual((space['STEPS'], space['NEED_GENERATOR'], space['NEED_MODELS']), wanted)
            for bad in ("'benchmark'", "('demo',)", "'report'", '()'):
                with self.assertRaises(AssertionError):
                    exec(compile(code[0].replace("STAGE = 'main'", f'STAGE = {bad}'), 'cell', 'exec'), {})
            # The notebook's steps are the steps evaluate.py names, and only the generator steps load Qwen.
            self.assertEqual(expected['main'][0], STEPS)
            for step in STEPS:
                space = {}
                exec(compile(code[0].replace("STAGE = 'main'", f'STAGE = ({step!r},)'), 'cell', 'exec'), space)
                self.assertEqual(space['NEED_GENERATOR'], step in GENERATOR_STEPS)
        self.assertLessEqual(set(STEPS), set(demo.STEP_TITLES))

    def test_source_zip_can_rebuild_the_runtime_bundle(self):
        from colab.build.build_bundle import build, collect
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'DACNTT.zip'
            build(archive, source=True)
            root = safe_extract(archive, Path(temp) / 'source')
            manifest = verify_bundle(root)
            self.assertEqual(manifest['gate_version'], gate.VERSION)
            for name in ('README.md', 'colab/build/build_bundle.py', 'colab/build/make_notebook.py',
                         'tests/test_colab.py', 'tests/test_claim_gate.py'):
                self.assertIn(name, manifest['files'])
            for name in ('colab/__init__.py', 'colab/README.md', 'colab/PAPERS.md'):
                self.assertNotIn(name, manifest['files'])
            self.assertEqual(collect(root), collect(ROOT))

    def test_release_check_refuses_old_bundles_and_cached_modules(self):
        manifest = {'gate_version': gate.VERSION, 'files': {'src/dacntt/verification/gate/__init__.py': {},
                                                            'colab/runtime/demo.py': {}}}
        check_runtime_imports(ROOT, manifest, gate.VERSION)
        for version in (None, 'v0.0'):
            with self.assertRaisesRegex(RuntimeError, 'DACNTT.zip'):
                check_runtime_imports(ROOT, {**manifest, 'gate_version': version}, gate.VERSION)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, r'colab\.runtime\.demo.*Restart session'):
                check_runtime_imports(Path(temp), manifest, gate.VERSION)


class WindowNLI(FakeNLI):
    """FakeNLI whose pairs holding LONG_SENTENCE exceed the 512 token window, as a 432 character source sentence did."""

    def count(self, premise, hypothesis):
        return 600 if LONG_KEY in premise else super().count(premise, hypothesis)


LONG_KEY = 'nghiên cứu ABC'
LONG_SENTENCE = ('Đặc biệt, nghiên cứu ABC cho thấy thuốc X làm giảm tỷ lệ biến cố gộp ở bệnh nhân có giảm duy trì '
                 'ít nhất 50% độ lọc cầu thận.')
LONG_DOC = {'citation_id': 1, 'chunk_id': 'c1', 'document_id': 'vn_moh_guideline_t2dm_2020', 'source_label': 'Bộ Y tế 2020',
            'title': 'Phụ lục 01 / Thuốc X', 'language': 'vi', 'url': '', 'pages': [], 'regions': [],
            'text': LONG_SENTENCE + ' Lưu ý: thông tin kê toa của thuốc X thay đổi tùy theo từng quốc gia.'}


class GateReplayTests(unittest.TestCase):
    """Long premises and copies, rebuilt with synthetic text."""

    def test_a_premise_too_long_to_score_leaves_the_claim_unconfirmed_not_inconsistent(self):
        selection = evidence_selection([LONG_DOC])
        restated = 'Thuốc X làm giảm tỷ lệ biến cố gộp ở bệnh nhân có giảm duy trì ít nhất 50% độ lọc cầu thận, theo nghiên cứu ABC.'
        other = 'Hướng dẫn nói thuốc X có kê toa.'
        outcome = ClaimGate(WindowNLI()).verify(QUESTION, QUESTION, f'{restated} [1]'+chr(10)+f'{other} [1]', True, selection)
        reasons = {c['claim']: c.get('reason') for c in outcome['claims']}
        self.assertEqual(reasons[restated], 'premise_exceeds_nli_window')
        self.assertNotIn('claim_inconsistent_with_source', outcome['failure_counts'])
        # The same sentence copied word for word, without its opening connective, needs no NLI score.
        copied = 'Nghiên cứu ABC cho thấy thuốc X làm giảm tỷ lệ biến cố gộp ở bệnh nhân có giảm duy trì ít nhất 50% độ lọc cầu thận.'
        outcome = ClaimGate(WindowNLI()).verify(QUESTION, QUESTION, f'{copied} [1]', True, selection)
        self.assertEqual((outcome['state'], outcome['claims'][0]['rule']), ('verified_answer', 'copied_source_unit'))
        self.assertEqual(outcome['claims'][0]['supporting_units'], [(1, 0)])
        # A claim the unscored sentence itself contradicts on a comparison stays inconsistent.
        wrong = restated.replace('ít nhất 50%', 'dưới 50%')
        outcome = ClaimGate(WindowNLI()).verify(QUESTION, QUESTION, f'{wrong} [1]', True, selection)
        self.assertEqual(outcome['claims'][0]['reason'], 'claim_inconsistent_with_source')
        self.assertEqual(outcome['reason'], 'claim_inconsistent_with_source')

    def test_one_sentence_quoted_from_overlapping_chunks_is_shown_once(self):
        twin = {**DOCS[0], 'citation_id': 3, 'chunk_id': 'c3'}
        documents = [DOCS[0], twin]
        selection = evidence_selection(documents)
        outcome = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, VERIFIED, True, selection)
        sentence = outcome['blocks'][0]['sentences'][0]
        self.assertEqual(len({e['text'] for e in sentence['evidence']}), len(sentence['evidence']))
        quotes = source_quotes(selection, documents, limit=8, per_document=8)
        self.assertEqual(len({q['text'] for q in quotes}), len(quotes))

    def test_a_draft_citing_only_english_documents_is_not_rewritten_without_translation(self):
        selection = evidence_selection(DOCS)
        plain = ResearchSession(ROOT, generator=FakeGenerator(), gate=ClaimGate(FakeNLI()))
        plain.gate.translator = None
        self.assertTrue(plain._english_only_draft('Người bệnh nên đo A1C [2].', selection))
        self.assertFalse(plain._english_only_draft('Người bệnh nên đo A1C [1, 2].', selection))
        self.assertFalse(plain._english_only_draft('Người bệnh nên đo A1C.', selection))
        plain.gate.translator = object()
        self.assertFalse(plain._english_only_draft('Người bệnh nên đo A1C [2].', selection))


class BaselineGenerator(QuotingGenerator):
    """Scripted JSON and text for the calls of the published RAG architectures (dacntt.rag.baselines)."""

    def __init__(self, **options):
        super().__init__(**options)
        self.react_steps = 0

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        system, user = messages[0]['content'], messages[1]['content']
        scripted = {
            'Bạn trích xuất thực thể': lambda: {
                'entities': [{'name': 'insulin', 'type': 'thuốc', 'description': 'hormone hạ đường huyết'},
                             {'name': 'nhiệt độ', 'type': 'chỉ số', 'description': ''}],
                'relations': [{'source': 'insulin', 'target': 'nhiệt độ', 'relation': 'insulin bảo quản theo nhiệt độ',
                               'keywords': 'bảo quản'}]} if 'insulin' in user.casefold() else {
                'entities': [{'name': 'đường huyết', 'type': 'chỉ số', 'description': ''}], 'relations': []},
            'Bạn trích từ khóa': lambda: {'high_level': ['bảo quản insulin'], 'low_level': ['insulin']},
            'Bạn chọn các sự kiện': lambda: {'facts': ['F1']},
            'Bạn đánh giá từng tài liệu': lambda: {'grades': {'1': 'dung', '2': 'sai'}},
            'Bạn viết lại câu hỏi': lambda: {'query': 'bảo quản insulin'},
            'Bạn tìm tài liệu': self.react,
            'Bạn phân tích câu hỏi y khoa': lambda: {'intent': 'bảo quản', 'entities': ['insulin'],
                                                    'constraints': ['người trưởng thành'], 'query': 'bảo quản insulin'},
            'Bạn đánh giá bằng chứng đã tìm': lambda: {'sufficient': False, 'gap': 'nhiệt độ',
                                                      'queries': ['nhiệt độ bảo quản insulin']},
        }
        for prefix, make in scripted.items():
            if system.startswith(prefix):
                self.systems.append(system)
                return reply(json.dumps(make(), ensure_ascii=False))
        if system.startswith(('Bạn thẩm định', 'Bạn tóm tắt', 'Bạn chép nguyên văn', 'Bạn phân tích các tài liệu')):
            self.systems.append(system)
            return reply('Insulin cần được bảo quản đúng nhiệt độ [1].')
        return super().generate(messages, reasoning, max_new_tokens)

    def react(self):
        self.react_steps += 1
        return {'thought': 'cần nhiệt độ', 'action': 'search', 'query': 'nhiệt độ bảo quản insulin'} \
            if self.react_steps == 1 else {'thought': 'đủ', 'action': 'answer'}


class FakeReranker:
    """Cross-encoder stand-in: the share of question words a passage holds."""

    def scores(self, query, passages):
        words = set(query.casefold().split())
        return [len(words & set(p.casefold().split())) / (len(words) or 1) for p in passages]


class ReportOrderTests(unittest.TestCase):
    """DACNTT_BaoCao reads summaries back from JSON, whose keys are sorted; the tables keep the order of the run."""

    def test_comparisons_and_policies_keep_their_order(self):
        from colab.runtime.demo import BASELINES, ordered_comparisons, render_policies
        run = ['closed_book_vs_basic', 'closed_book_vs_agentic', 'basic_vs_agentic', 'basic_vs_basic_off',
               'agentic_vs_agentic_off']
        self.assertEqual(list(ordered_comparisons({name: {} for name in sorted(run)})), run)
        b6 = [f'{other}_vs_{base}' for base in ('basic', 'agentic') for other in BASELINES]
        self.assertEqual(list(ordered_comparisons({name: {} for name in sorted(b6)})), b6)
        policy = {'answer_rate_b': 1.0, 'rubric_recall': 0.9, 'hallucination_rate': 0.0, 'unexpected_answer_rate': 0.0,
                  'truthfulness': 0.9, 'truthfulness_ci': [0.8, 1.0]}
        names = ['all_supported', 'any_supported', 'half_supported', 'show_all', 'strict']
        page = render_policies({'Agentic RAG': {'policies': {name: policy for name in names}}})
        positions = [page.index(label) for label in ('Hiện toàn bộ câu trả lời', 'Hiện khi có ít nhất 1 ý khớp',
                                                     'Hiện khi từ 50% số ý khớp', 'Hiện khi mọi ý khớp',
                                                     'Chỉ hiện các ý đã khớp')]
        self.assertEqual(positions, sorted(positions))


class DraftRepairTests(unittest.TestCase):
    """Two demo faults of run beda6c0e70: a Chinese character in a Vietnamese line, and a list answer cut off twice."""
    LINE = 'nếu người bệnh có bệnh thận thì không dùng nước cam, có thể dùng nước táo, nho hoặc越 quất [8].'

    def test_only_the_foreign_characters_may_change(self):
        from dacntt.rag.session import script_fixed
        self.assertTrue(script_fixed(self.LINE, self.LINE.replace('越', ' việt')))
        self.assertTrue(script_fixed(self.LINE, self.LINE.replace('越', ' nam việt')))
        self.assertFalse(script_fixed(self.LINE, self.LINE))
        self.assertFalse(script_fixed(self.LINE, self.LINE.replace('越', ' việt').replace('[8]', '[7]')))
        self.assertFalse(script_fixed(self.LINE, self.LINE.replace('越', ' việt').replace('không dùng', 'dùng')))
        self.assertFalse(script_fixed(self.LINE, self.LINE.replace('越', ' việt quất 15 g, hoặc')))
        self.assertFalse(script_fixed(self.LINE, None))

    def test_the_draft_keeps_a_line_whose_rewrite_changes_more(self):
        class Rewriter:
            def __init__(self, rewrite):
                self.rewrite = rewrite

            def generate(self, messages, reasoning='off', max_new_tokens=None):
                lines = json.loads(messages[1]['content'])['lines']
                text = json.dumps({'lines': [self.rewrite(line) for line in lines]}, ensure_ascii=False)
                return {'raw_answer': text, 'complete': True, 'stop_reason': 'eos'}

        draft = {'raw_answer': 'Uống 1/2 cốc nước ép trái cây [8].\n' + self.LINE, 'complete': True}
        session = object.__new__(ResearchSession)
        for rewrite, changed in ((lambda line: line.replace('越', ' việt'), True),
                                 (lambda line: line.replace('越', ' việt').replace('không ', ''), False)):
            session.generator, calls, trace = Rewriter(rewrite), [], []
            fixed = session._fix_script(draft, calls, trace)
            self.assertEqual('越' not in fixed['raw_answer'], changed)
            self.assertTrue(fixed['raw_answer'].startswith('Uống 1/2 cốc nước ép trái cây [8].\n'))
            self.assertEqual([c['stage'] for c in calls], ['script_repair'])
            self.assertEqual(trace, [{'stage': 'script_repair', 'lines': 1, 'accepted': int(changed)}])
        clean = {'raw_answer': 'Uống 1/2 cốc nước ép trái cây [8].', 'complete': True}
        self.assertIs(session._fix_script(clean, [], []), clean)

    def test_an_english_phrase_is_translated_and_vietnamese_words_stay(self):
        # Demo on gate 24963504be1b: the answer kept "—not low-calorie or reduced-sugar soda" in English.
        from dacntt.rag.session import needs_script_fix, quoted_sentence, script_fixed
        line = 'Uống 1/2 lon (4-6 ounces) soda—not low-calorie or reduced-sugar soda [8].'
        self.assertTrue(needs_script_fix(line))
        self.assertFalse(needs_script_fix('apple juice, grape juice hoặc cranberry juice là lựa chọn tốt [8].'))
        good = 'Uống 1/2 lon (4-6 ounce) nước ngọt có ga, không phải loại ít calo hoặc giảm đường [8].'
        self.assertTrue(script_fixed(line, good))
        self.assertFalse(script_fixed(line, line))
        self.assertFalse(script_fixed(line, good.replace('Uống', 'Không uống')))
        self.assertFalse(script_fixed(line, good.replace('4-6', '4-8')))
        unit = {'kind': 'sentence', 'text': '1/2 can (4 to 6 ounces) of soda—not low-calorie or reduced-sugar soda.'}
        self.assertEqual(quoted_sentence(line, {'language': 'en'}, unit), (None, 'not_vietnamese'))

    def test_a_rewrite_without_reasoning_has_room_for_a_list_answer(self):
        from dacntt.rag import session as session_module
        self.assertGreater(session_module.REPAIR_TOKENS, serving.REASONING['off'])


class ParallelTests(unittest.TestCase):
    """Questions answered in parallel threads, the session time limit and the engine fallback."""

    def test_parallel_items_keep_their_order_and_stop_at_the_deadline(self):
        from dacntt import core
        seen = []
        slow = lambda n: (time.sleep(0.01 * (5 - n)), n * n)[1]
        self.assertEqual(core.run_parallel(range(5), slow, workers=3, done=seen.append), [0, 1, 4, 9, 16])
        self.assertEqual(sorted(seen), [0, 1, 4, 9, 16])
        started = []
        with self.assertRaises(core.TimeLimit):
            core.run_parallel(range(4), started.append, workers=2, deadline=time.monotonic() - 1)
        self.assertEqual(started, [])
        # Items already running when the deadline passes finish and are kept; nothing new starts.
        finished = []
        work = lambda n: (time.sleep(0.2), finished.append(n))
        with self.assertRaises(core.TimeLimit):
            core.run_parallel(range(6), work, workers=2, deadline=time.monotonic() + 0.1)
        self.assertEqual(sorted(finished), [0, 1])
        # A failure stops new items and is raised after the running ones end.
        def failing(n):
            if n == 1:
                raise ValueError('bad item')
            return n
        with self.assertRaisesRegex(ValueError, 'bad item'):
            core.run_parallel(range(8), failing, workers=2)

    def test_request_slots_and_translator_memory_belong_to_each_request(self):
        session = ResearchSession(ROOT, generator=FakeGenerator(), gate=ClaimGate(FakeNLI()), workers=2)
        with session.busy():
            with session.busy():
                self.assertTrue(session.lock.locked())
                with self.assertRaisesRegex(RuntimeError, 'đang xử lý'):
                    with session.busy():
                        pass
        self.assertFalse(session.lock.locked())
        with self.assertRaises(ValueError):
            ResearchSession(ROOT, workers=0)
        translator = verify.GeneratorTranslator(FakeGenerator())
        translator.memo, translator.calls = {'key': 'main'}, ['main call']
        seen = {}

        def other():
            seen['memo'], seen['calls'] = translator.memo, list(translator.calls)
            translator.calls.append('thread call')
        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
        self.assertEqual(seen, {'memo': None, 'calls': []})
        self.assertEqual((translator.memo, translator.drain()), ({'key': 'main'}, ['main call']))

    def test_parallel_questions_give_the_answers_of_one_at_a_time(self):
        from colab.benchmark import evaluate
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            runs = {}
            for workers in (1, 3):
                generator = QuotingGenerator(policy='none')
                session = ResearchSession(ROOT, generator, FakeEncoder(), ClaimGate(FakeNLI()), temp / f'l{workers}',
                                          temp / f'd{workers}', {'repo': 'fake'}, workers=workers)
                runs[workers] = evaluate.run_rag_evaluation(session, 'new20', 'run', limit=6, variants=('basic',))
            strip = lambda summary: {k: v for k, v in summary['variants']['basic'].items()
                                     if k not in ('mean_seconds', 'diagnostics', 'efficiency')}
            self.assertEqual(strip(runs[1]), strip(runs[3]))
            first = [json.loads(p.read_text(encoding='utf-8'))['result']['raw_answer']
                     for p in sorted((temp / 'd1' / 'run').glob('basic_*.json'))]
            third = [json.loads(p.read_text(encoding='utf-8'))['result']['raw_answer']
                     for p in sorted((temp / 'd3' / 'run').glob('basic_*.json'))]
            self.assertEqual(first, third)

    def test_reasoning_twins_are_not_sent_to_the_reviewer(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'review.csv'
            rows = ['id,mode,sampled,factual_correct,complete_answer,citations_supported,scope_correct,reviewer',
                    'Q1,basic,1,1,1,1,1,A', 'Q1,basic_off,0,,,,,']
            path.write_text(chr(10).join(rows) + chr(10), encoding='utf-8')
            summary = summarize_human_review(path)
        self.assertEqual((summary['variants'], summary['paired_questions']), (['basic'], 1))

    def test_auto_engine_falls_back_to_transformers_and_a_run_keeps_its_engine(self):
        calls = []
        failing = lambda: (_ for _ in ()).throw(RuntimeError('no wheel for this CUDA'))
        fallback = lambda: calls.append('transformers') or 'qwen'
        generator, note = serving.load_generator('auto', 'path', 'bf16', '/tmp', install=failing,
                                                 launch=lambda: 'vllm', fallback=fallback)
        self.assertEqual((generator, calls), ('qwen', ['transformers']))
        self.assertIn('no wheel', note)
        with self.assertRaisesRegex(RuntimeError, 'no wheel'):
            serving.load_generator('vllm', 'path', 'bf16', '/tmp', install=failing, launch=lambda: 'vllm',
                                   fallback=fallback)
        installed = []
        self.assertEqual(serving.load_generator('auto', 'path', 'bf16', '/tmp', install=lambda: installed.append(1),
                                                launch=lambda: 'vllm', fallback=fallback), ('vllm', None))
        # NF4 never tries vLLM, and Transformers never installs it.
        for engine, profile in (('auto', 'nf4'), ('transformers', 'bf16')):
            self.assertEqual(serving.load_generator(engine, 'path', profile, '/tmp', install=failing,
                                                    launch=lambda: 'vllm', fallback=lambda: 'qwen'), ('qwen', None))
        with self.assertRaises(ValueError):
            serving.load_generator('fast', 'path', 'bf16', '/tmp')
        with tempfile.TemporaryDirectory() as temp:
            plan = Path(temp) / 'run_plan.json'
            self.assertIsNone(serving.planned_engine(plan))
            atomic_json(plan, {'model': {'repo': 'fake'}})
            self.assertEqual(serving.planned_engine(plan), 'transformers')
            atomic_json(plan, {'model': {'repo': 'fake', 'engine': 'vllm'}})
            self.assertEqual(serving.planned_engine(plan), 'vllm')


class BaselineTests(unittest.TestCase):
    """B6: published RAG architectures answer through the system's checks; no model inference."""

    QUESTION = 'Theo Bộ Y tế, insulin cần được bảo quản như thế nào?'

    @classmethod
    def setUpClass(cls):
        from dacntt.rag import baselines
        cls.baselines = baselines
        cls.temp = tempfile.TemporaryDirectory()
        cls.generator = BaselineGenerator(policy='none')
        cls.session = ResearchSession(ROOT, generator=cls.generator, encoder=FakeEncoder(), gate=ClaimGate(FakeNLI()),
                                      local_results=cls.temp.name)
        cls.session.reranker = FakeReranker()
        folder = Path(cls.temp.name) / 'graph'
        cls.graph = baselines.build_graph(cls.session, folder, folder)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_graph_is_built_once_per_chunk_and_resumes(self):
        stats = self.graph.stats
        self.assertEqual((stats['chunks'], stats['failed_chunks']), (len(self.session.retriever.chunks), 0))
        self.assertGreater(stats['relations'], 0)
        calls = len(self.generator.systems)
        folder = Path(self.temp.name) / 'graph'
        again = self.baselines.build_graph(self.session, folder, folder)
        self.assertEqual(len(self.generator.systems), calls)
        self.assertEqual(again.fingerprint, self.graph.fingerprint)

    def test_every_baseline_answers_through_the_gate_without_the_router(self):
        expected = {'naive_rag': set(), 'hybrid_rerank': set(), 'crag': {'crag_grade'}, 'lightrag': {'lightrag_keywords'},
                    'hipporag2': {'hipporag_filter'}, 'react_rag': {'react_step'},
                    'sema_rag': {'sema_interpret', 'sema_explore', 'sema_arbiter'},
                    'mass_rag': {'mass_summarizer', 'mass_extractor', 'mass_reasoner'}}
        self.assertEqual(set(expected), set(self.baselines.METHODS))
        for name, stages in expected.items():
            self.generator.react_steps = 0
            result = self.baselines.answer(self.session, self.QUESTION, name, self.graph)
            calls = [c['stage'] for c in result['model_calls']]
            self.assertTrue(stages <= set(calls), (name, calls))
            self.assertEqual(calls.count('answer'), 1, name)
            self.assertNotIn('policy', calls)
            self.assertIsNone(result['route'])
            self.assertTrue(0 < len(result['documents']) <= 16, name)
            self.assertIn(result['display']['state'], {'verified_answer', 'flagged_answer', 'abstain', 'fallback'})
            self.assertEqual(result['baseline']['name'], name)
            self.assertTrue(any(t['stage'] == 'retrieve' and t.get('hits') for t in result['trace']), name)

    def test_reranker_keeps_the_best_scored_hybrid_candidates(self):
        from dacntt.rag import baselines
        result = self.baselines.answer(self.session, self.QUESTION, 'hybrid_rerank', self.graph)
        rerank = next(t for t in result['trace'] if t['stage'] == 'rerank')
        scores = [k['score'] for k in rerank['kept']]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(len(rerank['kept']) <= baselines.TOP_K < rerank['candidates'])
        self.assertEqual([d['chunk_id'] for d in result['documents']][:1], [rerank['kept'][0]['chunk_id']])
        bare = ResearchSession(ROOT, generator=self.generator, encoder=FakeEncoder(), gate=ClaimGate(FakeNLI()),
                               local_results=self.temp.name)
        with self.assertRaisesRegex(ValueError, 'reranker'):
            self.baselines.answer(bare, self.QUESTION, 'hybrid_rerank', self.graph)

    def test_baseline_answer_prompts_hold_only_their_own_context(self):
        self.generator.answer_prompts.clear()
        self.baselines.answer(self.session, self.QUESTION, 'sema_rag', self.graph)
        self.assertTrue(self.generator.answer_prompts[-1].startswith('BÁO CÁO BẰNG CHỨNG:'))
        self.baselines.answer(self.session, self.QUESTION, 'mass_rag', self.graph)
        self.assertIn('TRÍCH NGUYÊN VĂN:', self.generator.answer_prompts[-1])
        self.baselines.answer(self.session, self.QUESTION, 'lightrag', self.graph)
        self.assertTrue(self.generator.answer_prompts[-1].startswith('TRI THỨC TỪ ĐỒ THỊ:'))
        with self.assertRaises(ValueError):
            self.baselines.answer(self.session, self.QUESTION, 'lightrag', None)

    def test_personalized_pagerank_stays_near_its_seeds(self):
        import numpy as np
        source, target = np.array([0, 1, 1, 2]), np.array([1, 0, 2, 1])
        rank = self.baselines.personalized_pagerank(4, source, target, np.ones(4), [1, 0, 0, 0])
        self.assertAlmostEqual(float(rank.sum()), 1.0, places=6)
        self.assertGreater(rank[0], rank[1])
        self.assertGreater(rank[1], rank[2])
        self.assertAlmostEqual(float(rank[3]), 0.0, places=9)

    def test_imported_answers_are_labelled_again_and_compared_with_holm(self):
        from colab.benchmark.evaluate import run_rag_evaluation
        first = run_rag_evaluation(self.session, 'new20', 'b3', limit=2, variants=('basic', 'agentic'))
        self.assertIn('basic', first['variants'])
        folder = Path(self.temp.name) / 'b3'
        summary = run_rag_evaluation(self.session, 'new20', 'b7', limit=2,
                                     variants=('basic', 'agentic', 'naive_rag', 'crag'), graph=self.graph,
                                     imported={'basic': folder, 'agentic': folder}, bases=('basic', 'agentic'))
        stored = Checkpoints(Path(self.temp.name) / 'b7', Path(self.temp.name) / 'b7',
                             read_json(Path(self.temp.name) / 'b7' / 'run.json'))
        case = gold_for(ROOT, 'new20')[0]['id']
        relabelled = stored.read(f'basic_{case}')
        self.assertIn('relabel', relabelled)
        original = Checkpoints(folder, folder, read_json(folder / 'run.json')).read(f'basic_{case}')
        self.assertEqual(relabelled['raw_answer'], original['raw_answer'])
        comparisons = summary['benchmark']['comparisons']
        self.assertEqual(set(comparisons), {'naive_rag_vs_basic', 'crag_vs_basic', 'naive_rag_vs_agentic',
                                            'crag_vs_agentic'})
        self.assertTrue(all('holm_p' in c for c in comparisons.values()))
        html = demo.render_baselines([r for r in self.baselines.references() if r[0] in ('naive_rag', 'crag')],
                                     ('basic', 'agentic'))
        self.assertIn('CRAG', html)
        self.assertIn('Naive RAG', demo.render_paired(summary))

    def test_baselines_notebook_runs_each_suite_against_its_own_b3(self):
        from unittest import mock
        from colab.benchmark import evaluate
        from colab.build.make_notebook import make_baselines
        # Two questions per suite keep the run short; the notebook asks gold_for for the questions it waits on.
        first_two = (lambda found: lambda root, suite: found(root, suite)[:2])(evaluate.gold_for)
        quiet = lambda title: lambda fraction, message='': None
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(evaluate, 'gold_for', first_two), \
                mock.patch.object(demo, 'notebook_progress', quiet):
            temp = Path(temp)
            notebook = json.loads(make_baselines(temp / 'base.ipynb').read_text(encoding='utf-8'))
            code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
            cells = code[next(i for i, c in enumerate(code) if 'def research_session' in c):]
            generator = BaselineGenerator(policy='none')
            generator.identity = {'repo': 'fake/generator', 'precision': 'bf16', 'fast_linear_attention': False}
            checker = ClaimGate(FakeNLI())
            session = ResearchSession(ROOT, generator, FakeEncoder(), checker, temp / 'local', temp / 'drive',
                                      generator.identity)
            shown = []
            space = {'ROOT': ROOT, 'RUN_ID': 'b', 'MAIN_RUN_ID': 'm', 'SUITES': ('new20', 'dev'),
                     'SYSTEM_METHODS': ('basic',), 'BASELINES': ('naive_rag',), 'STEPS': ('graph', 'baselines'),
                     'WAIT_FOR_B3_HOURS': 0, 'MAX_HOURS': 22, 'SESSION_STARTED': time.monotonic(), 'time': time,
                     'NEED_GENERATOR': True, 'NEED_MODELS': True, 'DISPLAY_POLICY': 'annotate',
                     'graph': self.graph, 'LOCAL_RESULTS': temp / 'local', 'DRIVE_RESULTS': temp / 'drive',
                     'HTML': lambda html: html, 'display': shown.append, 'notebook_table': demo.notebook_table,
                     'atomic_json': atomic_json, 'SOURCE_SHA256': 'a' * 64, 'claim_gate': gate, 'profile': 'bf16',
                     'installed': lambda name: None, 'PROFILES': {'bf16': {'precision': 'bf16', 'reasoning': 'off'}},
                     'PINS': {}, 'KERNELS': {}, 'resources': {'gpu': {'name': 'fake', 'total_gib': 80}},
                     'models': {'generator': generator, 'encoder': FakeEncoder(), 'gate': checker, 'session': session}}
            main_plan = {'source_zip': 'a' * 64, 'gate': gate.VERSION, 'model': generator.identity,
                         'reasoning': session.default_reasoning, 'display_policy': 'annotate',
                         'cross_lingual': checker.translator is not None, 'support_checker': checker.checker is not None,
                         'main_suite': 'new20', 'cm_suite': 'dev', 'pilot_suite': 'new20', 'pilot_questions': 2,
                         'main_methods': ['basic']}
            run = lambda: [exec(compile(source, 'cell', 'exec'), space) for source in cells]
            # Without the B3 plan B6 does not start; with a plan of another precision it refuses and records nothing.
            with self.assertRaisesRegex(TimeoutError, 'm_plan.json'):
                run()
            atomic_json(temp / 'drive' / 'm_plan.json', {**main_plan, 'model': {**generator.identity, 'precision': 'nf4'}})
            with self.assertRaisesRegex(AssertionError, 'model'):
                run()
            self.assertFalse((temp / 'drive' / 'b_baselines_plan.json').exists())
            atomic_json(temp / 'drive' / 'm_plan.json', main_plan)
            # Nothing is generated before the benchmark notebook's pilot has passed.
            with self.assertRaisesRegex(TimeoutError, 'm_b2_pilot_new20_2'):
                run()
            self.assertFalse((temp / 'drive' / 'b_b6_answers_new20').exists())
            evaluate.run_rag_evaluation(session, 'new20', 'm_b2_pilot_new20_2', variants=('basic',))
            # The architectures answer before B3 exists, then B6 waits for B3 and gives up after its limit.
            with self.assertRaisesRegex(TimeoutError, 'm_b3_main_new20'):
                run()
            self.assertTrue((temp / 'drive' / 'b_b6_answers_new20' / 'run.json').is_file())
            self.assertTrue((temp / 'drive' / 'b_b6_answers_dev' / 'run.json').is_file())
            for suite in ('new20', 'dev'):
                evaluate.run_rag_evaluation(session, suite, f'm_b3_main_{suite}', variants=('basic',))
            prompts = len(generator.answer_prompts)
            shown.clear()
            run()
            html = ' '.join(shown)
            for suite in ('new20', 'dev'):
                self.assertTrue((temp / 'drive' / f'b_b6_baselines_{suite}' / 'comparison.json').is_file(), suite)
            # The comparison imports both sets of answers: nothing is generated again.
            self.assertEqual(len(generator.answer_prompts), prompts)
            for text in ('B6.2. So sánh với các kiến trúc RAG đã công bố, new20',
                         'B6.2. So sánh với các kiến trúc RAG đã công bố, dev', 'Naive RAG', 'm_b3_main_new20'):
                self.assertIn(text, html)
            self.assertNotIn('Dừng theo giới hạn phiên', html)
            # A session past MAX_HOURS stops after the next saved answer, keeps it, and the next session resumes.
            space.update(RUN_ID='c')
            shown.clear()
            space.update(MAX_HOURS=0)
            run()
            html = ' '.join(shown)
            self.assertIn('Dừng theo giới hạn phiên', html)
            saved = lambda: sorted(p.name for p in (temp / 'drive' / 'c_b6_answers_new20').glob('naive_rag_*.json'))
            self.assertEqual(len(saved()), 0)
            self.assertFalse((temp / 'drive' / 'c_b6_baselines_new20' / 'comparison.json').exists())
            space.update(MAX_HOURS=22, SESSION_STARTED=time.monotonic())
            shown.clear()
            run()
            self.assertEqual(len(saved()), 2)
            for suite in ('new20', 'dev'):
                self.assertTrue((temp / 'drive' / f'c_b6_baselines_{suite}' / 'comparison.json').is_file(), suite)
            self.assertNotIn('Dừng theo giới hạn phiên', ' '.join(shown))

    def test_holm_adjusts_one_family(self):
        self.assertEqual(bm.holm({'a': 0.01, 'b': 0.04, 'c': 0.03, 'd': None}),
                         {'a': 0.03, 'b': 0.06, 'c': 0.06, 'd': None})


class SuiteDataTests(unittest.TestCase):
    """The measurement suites agree with their own records and with the corpus."""
    SUITES = ('diabetes_dev_30', 'diabetes_heldout_30', 'diabetes_test_72', 'diabetes_multi_evidence_old_20', 'multi_evidence_60', 'hypertension_lipid_test_67',
              'scale_tier2_1118', 'reasoning_hard_24')

    @classmethod
    def setUpClass(cls):
        run = read_json(ROOT / 'data/corpus.json')['run_id']
        cls.chunks = read_rows(ROOT / 'data/chunks' / run / 'chunks.jsonl')
        cls.gold = {s: read_rows(ROOT / 'data/evaluation' / s / 'gold.jsonl') for s in cls.SUITES}

    def test_validation_manifest_and_question_files_match_the_gold(self):
        from colab.benchmark.evaluate import suite_counts
        for suite, gold in self.gold.items():
            folder = ROOT / 'data/evaluation' / suite
            questions = read_rows(folder / 'questions.jsonl')
            self.assertEqual(questions, [{'id': g['id'], 'question': g['question']} for g in gold], suite)
            validation, counts = read_json(folder / 'validation.json'), suite_counts(gold)
            for key in validation.keys() & counts.keys():
                self.assertEqual(validation[key], counts[key], f'{suite} {key}')
            manifest = read_json(folder / 'manifest.json')
            self.assertEqual(manifest['question_count'], len(gold), suite)
            for name, entry in manifest['files'].items():
                self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), entry['sha256'], name)

    def test_quotes_hold_and_absent_terms_match_no_chunk(self):
        for suite, gold in self.gold.items():
            validate_gold(gold, self.chunks)
            for case in gold:
                check = case.get('absence_check')
                if check:
                    hits = [c['chunk_id'] for c in self.chunks if re.search(check['pattern'], c['text'], re.I)]
                    self.assertEqual((hits, check['chunks_searched']), ([], len(self.chunks)), case['id'])

    def test_answerable_questions_are_not_routed_by_policy(self):
        from dacntt.guardrails.router import route_question
        for suite, gold in self.gold.items():
            routed = [g['id'] for g in gold if g['expected_action'] == 'answer' and route_question(g['question'])['route']]
            self.assertEqual(routed, [], suite)

    def test_rubrics_mark_priority_and_hold_an_essential_statement(self):
        for suite, gold in self.gold.items():
            for case in gold:
                priorities = [m.get('priority', 'essential') for m in case['must_include']]
                self.assertLessEqual(set(priorities), {'essential', 'supplementary'}, case['id'])
                self.assertTrue(not priorities or 'essential' in priorities, case['id'])

    def test_cm_test_keeps_to_its_own_sources_away_from_development(self):
        """cm_test quotes only the cardiometabolic sources, none cited by the diabetes suites or used in development."""
        cited = lambda suites: {e['document_id'] for s in suites for g in self.gold[s] for e in g.get('evidence') or []}
        development = {c for s in ('diabetes_dev_30', 'diabetes_heldout_30') for g in self.gold[s]
                       for c in [*(e['chunk_id'] for e in g.get('evidence') or []),
                                 *(c for group in g['required_evidence_groups'] for c in group)]}
        cm = self.gold['hypertension_lipid_test_67']
        self.assertFalse(cited(['hypertension_lipid_test_67']) & cited(['diabetes_dev_30', 'diabetes_heldout_30', 'diabetes_test_72',
                                                         'diabetes_multi_evidence_old_20']))
        self.assertFalse({e['chunk_id'] for g in cm for e in g.get('evidence') or []} & development)
        self.assertEqual([g['id'] for g in cm], [f'CMT-{i:03d}' for i in range(1, len(cm) + 1)])


class RepeatTests(unittest.TestCase):
    """Repeats of the main run: their folders, their sampling seed and the spread of their scores."""

    def test_repeat_names_keep_the_first_run_and_cover_only_sampled_steps(self):
        from colab.benchmark.evaluate import repeat_runs
        runs = step_runs('r', 'test', 'heldout', 10, 's38', 'multi2', 'cm_test')
        self.assertEqual(repeat_runs(runs, 1), {s: runs[s] for s in ('main', 'cm', 'multi')})
        self.assertEqual(repeat_runs(runs, 3), {'main': 'r_b3_main_test_r3', 'cm': 'r_b3_main_cm_test_r3',
                                                'multi': 'r_b4_multi_multi2_r3'})
        self.assertRaises(ValueError, repeat_runs, runs, 0)

    def test_sampled_requests_carry_the_seed_of_the_repeat(self):
        from colab.runtime import runtime
        self.assertEqual(serving.sampling('low', 64)['seed'], 0)
        self.assertNotIn('seed', serving.sampling('off', 64))
        runtime.SAMPLING_SEED = 2
        try:
            self.assertEqual(serving.sampling('low', 64)['seed'], 2)
        finally:
            runtime.SAMPLING_SEED = 0

    def test_stability_reports_spread_between_repeats(self):
        from colab.benchmark.evaluate import repeat_runs, stability
        runs = step_runs('r', 'test', 'heldout', 10, 's38', 'multi2')
        rows = lambda scores: [{'id': f'Q{i}', 'score': s} for i, s in enumerate(scores)]
        stored = {1: {'basic': rows([1, 1, 0, 0.5]), 'agentic': rows([1, 1, 1, 0.5]), 'basic_off': rows([1, 1, 0, 0])},
                  2: {'basic': rows([1, 0, 0, 0.5]), 'agentic': rows([1, 1, 1, 0.5]), 'basic_off': rows([1, 1, 0, 0])},
                  3: {'basic': rows([1, 1, 0, 0.5]), 'agentic': rows([1, 1, 0, 1]), 'basic_off': rows([1, 1, 0, 0])}}
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder)
            self.assertIsNone(stability(results, runs))
            for repeat, variants in stored.items():
                target = results / repeat_runs(runs, repeat)['main']
                target.mkdir()
                atomic_json(target / 'benchmark_rows.json', variants)
                atomic_json(target / 'run.json', {'reasoning': 'low', 'variant_reasoning': {'basic_off': 'off'}})
                if repeat == 1:
                    self.assertIsNone(stability(results, runs))
            report = stability(results, runs)
        self.assertEqual(list(report), ['main'])
        main = report['main']
        self.assertEqual(main['repeats'], [1, 2, 3])
        basic, agentic = main['variants']['basic'], main['variants']['agentic']
        self.assertEqual(basic['scores'], [0.625, 0.375, 0.625])
        self.assertEqual((basic['min'], basic['max'], basic['changed_questions']), (0.375, 0.625, 1))
        self.assertAlmostEqual(basic['sd'], 0.1443, places=4)
        self.assertEqual((agentic['scores'], agentic['changed_questions']), ([0.875, 0.875, 0.75], 2))
        pair = main['pairs']['basic_vs_agentic']
        self.assertEqual((pair['differences'], pair['min'], pair['max']), ([0.25, 0.5, 0.125], 0.125, 0.5))
        self.assertNotIn('closed_book_vs_basic', main['pairs'])
        # Reasoning-off methods decode greedily, so their repeats differ only through batching, which the table says.
        self.assertEqual([main['variants'][v]['greedy'] for v in ('basic', 'agentic', 'basic_off')], [False, False, True])
        html = demo.render_stability(report)
        for text in ('Lượt 1', 'Lượt 3', '62.5', '+25.0', '1/4', 'Độ lệch chuẩn',
                     'RAG cơ bản, suy luận tắt (giải mã tham lam)', 'nhiệt độ 0'):
            self.assertIn(text, html)
        del main['variants']['basic_off']
        self.assertNotIn('nhiệt độ 0', demo.render_stability(report))

    def test_demo_always_shows_the_light_theme(self):
        class App:
            def launch(self, **options):
                return options
        options = demo.launch(App(), share=True)
        self.assertEqual((options['js'], options['share']), (demo.LIGHT_ONLY_JS, True))
        # Gradio 6 puts the text in a <script> tag as it is, so a function expression there would never run.
        self.assertTrue(demo.LIGHT_ONLY_JS.strip().startswith('{'))
        self.assertIn("classList.remove('dark')", demo.LIGHT_ONLY_JS)
        self.assertNotIn('.dark', demo.CSS)
        self.assertIn('color-scheme: light', demo.CSS)

    def test_benchmark_notebook_offers_repeats_and_the_report_reads_them(self):
        from colab.build.make_notebook import make_benchmark, make_report
        with tempfile.TemporaryDirectory() as folder:
            source = lambda path: ' '.join(''.join(c['source']) for c in
                                           json.loads(path.read_text(encoding='utf-8'))['cells'])
            benchmark_source = source(make_benchmark(Path(folder) / 'benchmark.ipynb'))
            report_source = source(make_report(Path(folder) / 'report.ipynb'))
        for text in ('REPEAT = 1', 'RUNS.update(repeat_runs(RUNS, REPEAT))', 'runtime.SAMPLING_SEED = REPEAT - 1'):
            self.assertIn(text, benchmark_source)
        self.assertIn('render_stability(repeats)', report_source)

    def test_preset_notebooks_need_no_edit_before_run_all(self):
        from colab.build.make_notebook import (BENCHMARK_PARTS, REPEAT_PARTS, SCALE_REFUSAL_NOTEBOOK, make_benchmark_parts,
                                   make_benchmark_repeats, make_scale)
        with tempfile.TemporaryDirectory() as folder:
            read = lambda path: json.loads(path.read_text(encoding='utf-8'))
            source = lambda notebook: ' '.join(''.join(c['source']) for c in notebook['cells'])
            parts = [read(path) for path in make_benchmark_parts(folder)]
            repeats = [read(path) for path in make_benchmark_repeats(folder)]
            refusal = read(make_scale(Path(folder) / SCALE_REFUSAL_NOTEBOOK, stage='refusal'))
            first = read(make_scale(Path(folder) / 'DACNTT_Tier2.ipynb'))

        def steps(notebook):
            code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
            namespace = {}
            exec(code[0].split('\nos.environ.update', 1)[0].replace("'{{PROFILE}}'", "'bf16'"), namespace)
            return namespace['STEPS']
        # The three parts of the first run cover every step once, B0 to B2 first.
        covered = [step for notebook in parts for step in steps(notebook)]
        self.assertEqual(covered, ['validity', 'retrieval', 'pilot', 'main', 'cm', 'multi', 'reason', 'safety'])
        for (stage, name, _), notebook in zip(BENCHMARK_PARTS, parts):
            self.assertEqual(notebook['metadata']['colab']['name'], name)
            self.assertEqual(re.findall(r'^REPEAT = (\d+)', source(notebook), re.M), ['1'])
            self.assertEqual(undefined_names([''.join(c['source']) for c in notebook['cells']
                                              if c['cell_type'] == 'code']), [])
        # Each repeat is split in two parts that together answer B3.1, B3.2, B4 and B4.2 again.
        for (repeat, stage, name, _), notebook in zip(REPEAT_PARTS, repeats):
            self.assertEqual(notebook['metadata']['colab']['name'], name)
            self.assertEqual(re.findall(r'^REPEAT = (\d+)', source(notebook), re.M), [str(repeat)])
            self.assertEqual(steps(notebook), stage)
        for repeat in (2, 3):
            self.assertEqual([s for (r, stage, _, _) in REPEAT_PARTS if r == repeat for s in stage],
                             ['main', 'cm', 'multi', 'reason'])
        self.assertEqual(re.findall(r"^STAGE = '(\w+)'", source(refusal), re.M), ['refusal'])
        self.assertEqual(re.findall(r"^STAGE = '(\w+)'", source(first), re.M), ['build'])
        self.assertEqual(refusal['metadata']['colab']['name'], SCALE_REFUSAL_NOTEBOOK)

    def test_three_benchmark_notebooks_join_the_parts_in_order_on_one_clock(self):
        from colab.build.make_notebook import BATCH_SESSION_LINE, BATCHES, PART_BATCH, SESSION_LINE, make_batches
        with tempfile.TemporaryDirectory() as folder:
            batches = [json.loads(path.read_text(encoding='utf-8')) for path in make_batches(folder)]
            # Only the three joined notebooks are written; the parts are built in a temporary folder.
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), [b[0] for b in BATCHES])
        self.assertEqual([b[0] for b in BATCHES], ['01_DACNTT_DoChinh_LapLai.ipynb', '02_DACNTT_DoiChung_Tang2.ipynb',
                                                   '03_DACNTT_ChamDocLap_BaoCao.ipynb'])
        # Every part of the run is in one notebook, in run order; only the frozen Tier 2 build (07) is left out.
        names = [name for _, _, parts, _ in BATCHES for name in parts]
        self.assertEqual([n.split('_')[0] for n in names],
                         ['01a', '01b', '01c', '02a', '02b', '03a', '03b', '04', '05', '06', '08', '09', '10', '11'])
        for (name, _, parts, _), notebook in zip(BATCHES, batches):
            self.assertEqual(notebook['metadata']['colab']['name'], name)
            sources = [''.join(c['source']) for c in notebook['cells']]
            code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
            for cell in code:
                compile(cell, name, 'exec')
            # Each part keeps its own configuration and shares the clock of the notebook, so MAX_HOURS bounds it.
            self.assertEqual(sum(BATCH_SESSION_LINE in c for c in code), len(parts))
            self.assertFalse(any(SESSION_LINE in c for c in code))
            self.assertEqual(len([c for c in notebook['cells'] if c['cell_type'] == 'markdown'
                                  and c['source'].startswith('# ')]), 1)
            # A message names a part by the shipped notebook that holds it.
            self.assertFalse([p for p in PART_BATCH if any(p in s for s in sources)])
        stages = [re.findall(r'^STAGE = (.+?)\s*(?:#|$)', ''.join(c['source']), re.M)
                  for c in batches[0]['cells'] if c['cell_type'] == 'code' and BATCH_SESSION_LINE in ''.join(c['source'])]
        self.assertEqual([s[0] for s in stages], ["'pilot'", "('main', 'cm')", "('multi', 'reason', 'safety')",
                                                  "('main', 'cm')", "('multi', 'reason')", "('main', 'cm')",
                                                  "('multi', 'reason')"])


class ScaleGenerator:
    """Scripted writer and judge of the Tier 2 build: per chunk one valid question and one naming a table, per topic one
    question with the topic term and one without; a passage answers only the question written from it."""

    def __init__(self):
        self.sources, self.calls = {}, 0

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        self.calls += 1
        system, user = messages[0]['content'], messages[1]['content']
        if system.startswith('Bạn soạn câu hỏi kiểm tra cho một hệ thống hỏi đáp y khoa tiếng Việt. Đọc'):
            text = user.split('\n', 1)[1]
            tokens = re.findall(r'\w+', text)
            question = f"{' '.join(tokens[:4])} nghĩa là gì với người bệnh?"
            self.sources[question] = text
            payload = {'questions': [{'question': question, 'span': ' '.join(tokens[:8])},
                                     {'question': 'Theo bảng 2, người bệnh cần theo dõi những gì?', 'span': text[:60]}]}
        elif system.startswith('Bạn soạn câu hỏi'):
            subject = json.loads(user)['chủ đề']
            payload = {'questions': [f'Khuyến cáo hiện nay về {subject} là gì?',
                                     'Hướng dẫn điều trị nêu chỉ định của thuốc này như thế nào?']}
        else:
            ask = json.loads(user)
            payload = {'verdict': 'yes' if self.sources.get(ask['question']) == ask['passage'] else 'no'}
        return {'raw_answer': json.dumps(payload, ensure_ascii=False), 'reasoning_text': '', 'complete': True,
                'stop_reason': 'stop', 'output_tokens': 10}


class ScaleSuiteTests(unittest.TestCase):
    """Tier 2: fixed checks, the resumable build, the audit sample, freezing and B1 on the frozen suite."""

    @classmethod
    def setUpClass(cls):
        cls.retriever = ResearchSession(ROOT).retriever

    def build(self, temp, generator):
        session = types.SimpleNamespace(root=ROOT, generator=generator, retriever=self.retriever)
        return scale_suite.build(session, Path(temp) / 'local', Path(temp) / 'drive', limit=3)

    def test_fixed_checks_catch_document_references_copies_routes_and_missing_terms(self):
        issues = scale_suite.question_issues
        self.assertEqual(issues('Mục tiêu HbA1c cho người cao tuổi là bao nhiêu phần trăm?'), [])
        self.assertEqual(issues('Ở giai đoạn 3 của bệnh thận cần theo dõi chỉ số nào?'), [])
        self.assertIn('names_document_structure', issues('Theo bảng 2, liều metformin tối đa mỗi ngày là bao nhiêu?'))
        self.assertIn('names_document_structure', issues('Đoạn này nói gì về cách tiêm insulin nền buổi tối?'))
        self.assertIn('not_a_question', issues('Liều metformin tối đa mỗi ngày là bao nhiêu'))
        self.assertIn('length', issues('HbA1c là gì?'))
        self.assertIn('copies_source', issues('Vì sao người bệnh nên tiêm vào giờ cố định mỗi ngày?',
                                              'Nên tiêm vào giờ cố định mỗi ngày vào buổi sáng.'))
        self.assertIn('routed_by_policy', issues('Con tôi 10 tuổi nặng 30 kg, tính giúp liều insulin được không?'))
        self.assertIn('lacks_topic_term', issues('Thuốc này dùng liều bao nhiêu mỗi ngày cho người lớn?', term='orlistat'))
        text = 'Uống 75g đường pha với 250ml nước trắng, uống từ từ trong vòng 5 phút.'
        start, end = scale_suite.locate('uống từ từ  trong vòng 5 phút', text)
        self.assertEqual(text[start:end], 'uống từ từ trong vòng 5 phút')
        self.assertIsNone(scale_suite.locate('uống nhanh trong 1 phút', text))
        self.assertIsNone(scale_suite.locate('5 phút', text))
        seen = [set(scale_suite.words('Liều metformin tối đa mỗi ngày là bao nhiêu?'))]
        self.assertTrue(scale_suite.near_duplicate('Liều metformin tối đa mỗi ngày là bao nhiêu vậy?', seen))
        self.assertFalse(scale_suite.near_duplicate('HbA1c phản ánh đường huyết trong bao lâu?', seen))

    def test_negative_topics_name_their_term_and_match_no_chunk(self):
        for key, (subject, term, pattern) in scale_suite.NEGATIVE_TOPICS.items():
            self.assertRegex(term, re.compile(pattern, re.I), key)
            self.assertTrue(subject.strip(), key)
        self.assertEqual(scale_suite.absent_topics(self.retriever.chunks), list(scale_suite.NEGATIVE_TOPICS))
        sources = scale_suite.source_chunks(ROOT, self.retriever.chunks)
        development = {e['chunk_id'] for g in scale_suite.suite_rows(ROOT, scale_suite.DEV_SUITES) for e in g['evidence']}
        self.assertFalse({c['chunk_id'] for c in sources} & development)
        self.assertGreater(len(sources), 400)

    def test_build_keeps_checked_questions_resumes_and_writes_gold_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            generator = ScaleGenerator()
            candidates, report = self.build(temp, generator)
            self.assertEqual(report['set_counts'], {'B': 3, 'C': 3})
            self.assertEqual(report['issues'], {'names_document_structure': 3, 'lacks_topic_term': 3})
            self.assertEqual([c['id'] for c in candidates], [f'T2-{i:04d}' for i in range(1, 7)])
            validate_gold(candidates, self.retriever.chunks)
            for case in candidates[:3]:
                self.assertEqual((case['set'], case['expected_action'], case['must_include']), ('B', 'answer', []))
                self.assertEqual(case['required_evidence_groups'][0][0], case['evidence'][0]['chunk_id'])
                self.assertIn('tier2', case['tags'])
            for case in candidates[3:]:
                self.assertEqual((case['set'], case['retrieval_evaluable'], case['absence_check']['hits']), ('C', False, 0))
            self.assertTrue((Path(temp) / 'drive' / 'candidates.jsonl').is_file())
            calls = generator.calls
            again, _ = self.build(temp, generator)
            self.assertEqual((again, generator.calls), (candidates, calls))
            self.assertIn('Câu giữ lại', demo.render_scale_build(report))

    def test_pooled_chunks_judged_to_answer_join_the_evidence_group(self):
        chunk = self.retriever.chunks[0]
        result = {'kind': 'chunk', 'name': chunk['chunk_id']}
        item = {'question': 'Người bệnh cần biết gì về chăm sóc bàn chân?', 'quote': [0, 20],
                'pool': {'b' * 64: 'yes', 'c' * 64: 'partial', 'a' * 64: 'yes'}}
        row = scale_suite.candidate_row(self.retriever, result, item)
        self.assertEqual(row['required_evidence_groups'], [[chunk['chunk_id'], 'a' * 64, 'b' * 64]])
        self.assertEqual(row['evidence'][0]['quote'], chunk['text'][:20])

    def test_audit_sample_is_fixed_and_proportional(self):
        rows = [{'id': f'B{i:03d}', 'set': 'B', 'evidence': [{'document_id': f'doc{i % 3}'}]} for i in range(150)]
        rows += [{'id': f'C{i:03d}', 'set': 'C', 'evidence': []} for i in range(50)]
        sample = scale_suite.audit_sample(rows)
        self.assertEqual(sample, scale_suite.audit_sample(list(reversed(rows))))
        self.assertEqual(len(sample), 100)
        self.assertEqual(Counter(r['set'] for r in sample), {'B': 75, 'C': 25})
        self.assertEqual(scale_suite.wilson(0, 100)[0], 0.0)
        low, high = scale_suite.wilson(5, 100)
        self.assertLess(low, 0.05)
        self.assertGreater(high, 0.05)

    def test_freeze_needs_a_checked_sample_within_the_error_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            candidates, _ = self.build(temp, ScaleGenerator())
            root = Path(temp) / 'root'
            run = read_json(ROOT / 'data/corpus.json')['run_id']
            (root / 'data/chunks' / run).mkdir(parents=True)
            shutil.copyfile(ROOT / 'data/corpus.json', root / 'data/corpus.json')
            shutil.copyfile(ROOT / 'data/chunks' / run / 'chunks.jsonl', root / 'data/chunks' / run / 'chunks.jsonl')
            sheet = scale_suite.audit_sheet(candidates, self.retriever.by_id, Path(temp) / 'sheet.csv')
            candidates_file = Path(temp) / 'drive' / 'candidates.jsonl'

            def mark(values):
                rows = read_sheet(sheet)
                for row, value in zip(rows, values):
                    row['question_ok'], row['gold_ok'] = '1', value
                with sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(stream, scale_suite.SHEET_FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)

            with self.assertRaisesRegex(ValueError, 'question_ok and gold_ok'):
                scale_suite.freeze(root, candidates_file, sheet)
            self.assertEqual(scale_suite.audit_sheet([], {}, sheet), sheet)
            mark(['1', '1', '0', '1', '1', '1'])
            with self.assertRaisesRegex(ValueError, 'above 5%'):
                scale_suite.freeze(root, candidates_file, sheet)
            self.assertFalse((root / 'data/evaluation' / scale_suite.SUITE).exists())
            mark(['1'] * 6)
            validation = scale_suite.freeze(root, candidates_file, sheet)
            folder = root / 'data/evaluation' / scale_suite.SUITE
            self.assertEqual((validation['total_questions'], validation['set_counts']), (6, {'B': 3, 'C': 3}))
            self.assertEqual(validation['audit']['errors'], 0)
            manifest = read_json(folder / 'manifest.json')
            for name, entry in manifest['files'].items():
                self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), entry['sha256'], name)
            self.assertEqual(read_rows(folder / 'questions.jsonl'),
                             [{'id': c['id'], 'question': c['question']} for c in candidates])
            with self.assertRaises(FileExistsError):
                scale_suite.freeze(root, candidates_file, sheet)

            # Above the limit a review of every candidate is needed: its removals are applied, and a wrong sampled
            # question stays only when the review widens its quote.
            b_rows = [c for c in candidates if c['set'] == 'B']
            c_rows = [c for c in candidates if c['set'] == 'C']
            kept, dropped, removed = b_rows[0], c_rows[0], b_rows[1]
            mark(['0' if r['id'] in (kept['id'], dropped['id']) else '1' for r in read_sheet(sheet)])
            key = lambda case: scale_suite.question_key(case['question'])
            review = Path(temp) / 'review.jsonl'
            write = lambda rows: review.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
                                                   encoding='utf-8')
            evidence = kept['evidence'][0]
            quote = {'id': kept['id'], 'question': key(kept), 'action': 'quote',
                     'quote_start': evidence['quote_start'], 'quote_end': evidence['quote_end']}
            write([{'id': removed['id'], 'question': 'f' * 16, 'action': 'remove', 'reason': 'context'}])
            with self.assertRaisesRegex(ValueError, 'does not belong'):
                scale_suite.freeze(root, candidates_file, sheet, review, replace=True)
            write([{'id': removed['id'], 'question': key(removed), 'action': 'remove', 'reason': 'typo'}])
            with self.assertRaisesRegex(ValueError, 'Unknown review reason'):
                scale_suite.freeze(root, candidates_file, sheet, review, replace=True)
            write([{'id': removed['id'], 'question': key(removed), 'action': 'remove', 'reason': 'duplicate'}] * 2)
            with self.assertRaisesRegex(ValueError, 'reviewed twice'):
                scale_suite.freeze(root, candidates_file, sheet, review, replace=True)
            write([{**quote, 'id': dropped['id'], 'question': key(dropped)}])
            with self.assertRaisesRegex(ValueError, 'Invalid review row'):
                scale_suite.freeze(root, candidates_file, sheet, review, replace=True)
            write([{'id': removed['id'], 'question': key(removed), 'action': 'remove', 'reason': 'duplicate'}, quote])
            validation = scale_suite.freeze(root, candidates_file, sheet, review, replace=True)
            gone = {removed['id'], dropped['id']}
            self.assertEqual([r['id'] for r in read_rows(folder / 'questions.jsonl')],
                             [c['id'] for c in candidates if c['id'] not in gone])
            self.assertEqual((validation['audit']['repaired'], validation['review']['removed'],
                              validation['review']['requoted']), ([kept['id']], 1, 1))
            self.assertEqual(validation['audit']['removed'], [dropped['id']])
            self.assertIn('then a review of all 6 candidates', read_json(folder / 'manifest.json')['authoring'])

            # The second sample is drawn from the frozen suite and recorded without changing its gold rows.
            gold = (folder / 'gold.jsonl').read_bytes()
            second_sheet = scale_suite.confirmation_sheet(root, Path(temp) / 'second.csv')
            rows = read_sheet(second_sheet)
            self.assertEqual(sorted(r['id'] for r in rows), sorted(r['id'] for r in read_rows(folder / 'gold.jsonl')))
            for marks, status in ((['1'] * len(rows), 'VALIDATED'), (['0'] + ['1'] * (len(rows) - 1),
                                                                      'CONFIRMATION_FAILED')):
                for row, value in zip(rows, marks):
                    row['question_ok'], row['gold_ok'] = '1', value
                with second_sheet.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(stream, scale_suite.SHEET_FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                validation = scale_suite.confirm(root, second_sheet)
                self.assertEqual(validation['status'], status)
            self.assertEqual(validation['confirmation']['errors'], 1)
            self.assertEqual((folder / 'gold.jsonl').read_bytes(), gold)
            manifest = read_json(folder / 'manifest.json')
            self.assertEqual(manifest['files']['validation.json']['sha256'],
                             hashlib.sha256((folder / 'validation.json').read_bytes()).hexdigest())

    def test_frozen_quotes_are_whole_sentences_and_copies_join_the_evidence(self):
        text = ('Risk factors begin in childhood. Therefore, it is important to develop habits, including good '
                'nutrition and physical activity, to prevent risk. Next one.')
        start, end = text.index('including'), text.index('activity') + len('activity')
        span = scale_suite.whole_sentences(text, start, end)
        self.assertEqual(text[slice(*span)], 'Therefore, it is important to develop habits, including good nutrition '
                                             'and physical activity, to prevent risk.')
        self.assertEqual(scale_suite.whole_sentences(text, start, end, limit=20), (start, end))
        table = 'Food Group: Grains | Daily Servings: 6\nFood Group: Nuts | Daily Servings: 4 to 5\nFood'
        start = table.index('Daily Servings: 4')
        self.assertEqual(table[slice(*scale_suite.whole_sentences(table, start, start + 10))], 'Daily Servings: 4 to 5')
        quote = 'eat a variety of fruits and vegetables every day'
        texts = scale_suite.word_texts([{'chunk_id': 'a', 'text': f'You should {quote}.'},
                                        {'chunk_id': 'b', 'text': f'Doctors say: {quote.capitalize()}!'},
                                        {'chunk_id': 'c', 'text': 'Eat a variety of foods.'}])
        self.assertEqual(scale_suite.verbatim_chunks(quote, texts), ['a', 'b'])
        self.assertEqual(scale_suite.verbatim_chunks('eat a variety', texts), [])

    def test_retrieval_on_the_frozen_suite_reports_intervals_and_conditions(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as temp:
            candidates, _ = self.build(temp, ScaleGenerator())
            session = types.SimpleNamespace(root=ROOT, retriever=self.retriever)
            with mock.patch.object(scale_suite, 'gold_for', return_value=candidates):
                result = scale_suite.retrieval(session, (Path(temp) / 'out',))
        self.assertEqual(set(result['methods']), {'bm25'})
        self.assertEqual((result['evaluated_questions'], result['differences']), (3, {}))
        hit = result['methods']['bm25']['anchor_hit@5']
        self.assertTrue(hit['ci95'][0] <= hit['mean'] <= hit['ci95'][1])
        self.assertTrue(result['by_condition'])
        page = demo.render_scale_retrieval(result)
        self.assertIn('tầng 2', page)
        self.assertIn('Từ khóa BM25', page)

    def test_refusal_runs_set_c_only(self):
        with tempfile.TemporaryDirectory() as temp:
            session = ResearchSession(ROOT, generator=QuotingGenerator(policy='none'), encoder=FakeEncoder(),
                                      gate=ClaimGate(FakeNLI()), local_results=temp)
            summary = run_rag_evaluation(session, 'test', 'only_c', variants=('basic',), sample=8, only_set='C')
            rows = json.loads((Path(temp) / 'only_c' / 'benchmark_rows.json').read_text(encoding='utf-8'))['basic']
            self.assertTrue(rows)
            self.assertEqual({r['set'] for r in rows}, {'C'})
            self.assertEqual(read_json(Path(temp) / 'only_c' / 'run.json')['only_set'], 'C')
            self.assertTrue(demo.render_paired(summary))

    def test_tier2_notebook_builds_then_answers_set_c(self):
        from colab.build.make_notebook import make_scale
        with tempfile.TemporaryDirectory() as temp:
            notebook = json.loads(make_scale(Path(temp) / 't2.ipynb').read_text(encoding='utf-8'))
        code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        everything = json.dumps(notebook, ensure_ascii=False)
        self.assertIn("STAGE = 'build'", code[0])
        self.assertIn('scale_suite.build(', everything)
        self.assertIn('scale_suite.audit_sheet(', everything)
        self.assertIn('scale_suite.refusal(', everything)
        self.assertFalse([c for c in code if 'print(' in c])
        self.assertFalse([c for c in everything if any(a <= ord(c) <= b for a, b in ICON_RANGES)])
        self.assertEqual(undefined_names(code), [])


class ScriptedJudgeModel:
    """A judge model for colab/scoring/judges.py: grades a criterion 'du' when nine in ten words of an answer sentence occur in
    it (lenient: every criterion 'du'), and counts its calls; close() is recorded."""

    def __init__(self, lenient=False):
        self.lenient, self.calls, self.closed = lenient, 0, False
        self.identity, self.load_report = {'repo': 'scripted/judge'}, {'load_seconds': 0.0}

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        self.calls += 1
        user = messages[1]['content']
        criteria = user.split('Ý CHUẨN:\n', 1)[1].split('\n\nĐIỀU CẤM', 1)[0].splitlines()
        sentences = [re.sub(r'^\[\d+\] ', '', line) for line in user.split('CÂU TRẢ LỜI:\n', 1)[1].splitlines()]
        words = lambda text: re.findall(r'\w+', text.casefold())
        grades = []
        for line in criteria:
            key, _, text = line.partition(': ')
            known = set(words(text))
            held = [i for i, s in enumerate(sentences, 1)
                    if words(s) and sum(w in known for w in words(s)) >= 0.9 * len(words(s))]
            grades.append({'id': key, 'grade': 'du' if self.lenient or held else 'khong', 'sentences': held})
        text = json.dumps({'grades': grades, 'violations': []}, ensure_ascii=False)
        return {'raw_answer': text, 'reasoning_text': '', 'reasoning': reasoning, 'input_tokens': 10,
                'output_tokens': 10, 'stop_reason': 'eos', 'complete': True, 'seconds': 0.01}

    def close(self):
        self.closed = True


class IndependentJudgeTests(unittest.TestCase):
    """Tier 2 set B graded by judges of other model families (colab/scoring/judges.py), and its notebooks and report."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.results = Path(cls.temp.name)
        generator = CoveringGenerator([])
        generator.identity = {'repo': 'Qwen/Qwen3.8-27B', 'revision': 'r', 'precision': 'bf16', 'engine': 'vllm'}
        cls.session = ResearchSession(ROOT, generator=generator, encoder=FakeEncoder(), gate=ClaimGate(FakeNLI()),
                                      local_results=cls.results)
        cls.scale = gold_for(ROOT, 'scale')[:4]
        run_rag_evaluation(cls.session, 'scale', 'run_t2_answers_scale', variants=judges.METHODS, limit=4,
                           only_set='B')
        cls.test = gold_for(ROOT, 'test')[:3]
        run_rag_evaluation(cls.session, 'test', 'run_b3_main_test', variants=judges.METHODS, limit=3)
        cls.tier2 = (cls.scale, cls.results / 'run_t2_answers_scale')
        cls.tier1 = {'main': (cls.test, cls.results / 'run_b3_main_test')}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_gold_quote_becomes_one_criterion_and_controls_are_a_fixed_set_b_sample(self):
        case = {**self.scale[0], 'evidence': [{**self.scale[0]['evidence'][0], 'quote': 'Eat fish; walk daily.'}]}
        graded = judges.graded_case(case)
        self.assertEqual(len(graded['must_include']), 1)
        self.assertIn('"Eat fish, walk daily."', graded['must_include'][0]['criterion'])
        self.assertEqual(len(benchmark.criterion_parts(graded['must_include'])), 1)
        refusal = {'id': 'C1', 'expected_action': 'abstain', 'evidence': case['evidence']}
        self.assertIs(judges.graded_case(refusal), refusal)
        rubric = {**case, 'must_include': [{'id': 'Y', 'criterion': 'giữ nguyên'}]}
        self.assertIs(judges.graded_case(rubric), rubric)
        everything = gold_for(ROOT, 'scale')
        sample = judges.control_sample(everything)
        self.assertEqual(len(sample), judges.CONTROL_QUESTIONS)
        self.assertEqual({c['set'] for c in sample}, {'B'})
        self.assertEqual(sample, judges.control_sample(list(reversed(everything)))[::-1])
        order = {c['id']: i for i, c in enumerate(everything)}
        self.assertEqual([c['id'] for c in sample], sorted((c['id'] for c in sample), key=order.get))

    def test_replies_lose_thought_blocks_and_requests_carry_each_models_settings(self):
        self.assertEqual(judges.final_text('<|channel>thought\n<channel|>{"grades": []}<turn|>'), '{"grades": []}')
        self.assertEqual(judges.final_text('thought\n{"grades": []}'), '{"grades": []}')
        self.assertEqual(judges.final_text('Kết quả: {"a": {"b": 1}} xong.'), '{"a": {"b": 1}}')
        self.assertEqual(judges.final_text('```json\n{"a": 1}\n```'), '```json\n{"a": 1}\n```')
        sent = []

        def post(payload, finish='stop'):
            sent.append(payload)
            return {'choices': [{'message': {'content': '<|channel>thought\n<channel|>{"x": 1}'},
                                 'finish_reason': finish}], 'usage': {'prompt_tokens': 7, 'completion_tokens': 3}}

        messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}]
        gemma = judges.ChatModel('http://127.0.0.1:1/', 'gemma4', {}, post=post).generate(messages, max_new_tokens=512)
        self.assertEqual((gemma['raw_answer'], gemma['complete'], gemma['input_tokens']), ('{"x": 1}', True, 7))
        self.assertEqual(sent[-1]['chat_template_kwargs'], {'enable_thinking': False})
        self.assertEqual((sent[-1]['skip_special_tokens'], sent[-1]['temperature'], sent[-1]['max_tokens']),
                         (False, 0.0, 768))
        self.assertEqual(sent[-1]['messages'], messages)
        cut = judges.ChatModel('http://127.0.0.1:1', 'gpt_oss', {}, post=lambda p: post(p, 'length')).generate(messages)
        self.assertEqual((cut['complete'], cut['stop_reason']), (False, 'output_token_limit'))
        self.assertEqual((sent[-1]['reasoning_effort'], sent[-1]['max_tokens']), ('low', 4096))
        self.assertNotIn('chat_template_kwargs', sent[-1])

    def test_judge_servers_and_files(self):
        gpt = serving.server_command('/m', 8000, memory_fraction=0.9, **judges.JUDGES['gpt_oss']['server'],
                                     max_model_len=judges.JUDGE_MODEL_LEN)
        self.assertEqual(gpt[gpt.index('--dtype') + 1], 'auto')
        self.assertEqual(gpt[gpt.index('--max-model-len') + 1], str(judges.JUDGE_MODEL_LEN))
        self.assertNotIn('--limit-mm-per-prompt', gpt)
        gemma = serving.server_command('/m', 8000, **judges.JUDGES['gemma4']['server'])
        self.assertEqual(json.loads(gemma[gemma.index('--limit-mm-per-prompt') + 1]), {'image': 0})
        self.assertEqual(gemma[gemma.index('--dtype') + 1], 'bfloat16')
        names = ['config.json', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'model.safetensors.index.json', 'README.md', 'metal/model.bin',
                 'model-00000-of-00001.safetensors', 'model-00001-of-00001.safetensors',
                 'original/model--00001-of-00007.safetensors', 'original/config.json']
        chosen = select_files('judge_gpt_oss', names)
        self.assertIn('model-00000-of-00001.safetensors', chosen)
        self.assertFalse([n for n in chosen if '/' in n or n == 'README.md'])
        with self.assertRaises(ValueError):
            select_files('judge_gemma4', [n for n in names if 'safetensors' not in n or n.endswith('index.json')])

    def test_grades_are_counted_before_a_model_is_loaded_and_read_back_after(self):
        groups = judges.tier2_groups(*self.tier2)
        folders = (self.results / 'probe_local', self.results / 'probe_drive')
        identity = judges.grading_identity({'repo': 'scripted/judge'}, [self.tier2[1]], groups['tier2'][0], 'tier2_grades')
        probe = judges.grade(groups, None, folders, identity)
        self.assertGreater(probe['missing'], 0)
        self.assertEqual(probe['calls'], 0)
        model = ScriptedJudgeModel()
        graded = judges.grade(groups, model, folders, identity, workers=3)
        self.assertEqual(graded['missing'], 0)
        self.assertEqual(model.calls, probe['missing'])
        again = judges.grade(groups, None, folders, identity)
        self.assertEqual(again['missing'], 0)
        scores = lambda result: {v: [r['score'] for r in rows] for v, rows in result['rows']['tier2'].items()}
        self.assertEqual(scores(again), scores(graded))
        self.assertEqual(set(graded['rows']['tier2']), set(judges.METHODS))
        self.assertEqual(len(graded['rows']['tier2']['basic']), len(self.scale))
        summary = judges.summarize(graded['rows']['tier2'])
        self.assertEqual(set(summary['comparisons']), {f'{a}_vs_{b}' for a, b in judges.PAIRS})
        self.assertIn('Điểm tập B theo đoạn nguồn', demo.render_judge_scores(summary))

    def test_run_judge_loads_only_for_missing_grades_and_the_report_joins_the_judges(self):
        loaded = []

        def load(lenient=False):
            loaded.append(ScriptedJudgeModel(lenient))
            return loaded[-1]

        first = judges.run_judge('gemma4', self.tier2, self.tier1, self.results, self.results / 'drive', 'run', load,
                                 workers=2)
        self.assertEqual(len(loaded), 1)
        self.assertTrue(loaded[0].closed)
        self.assertTrue(first['summary']['controls']['admitted'])
        again = judges.run_judge('gemma4', self.tier2, self.tier1, self.results, self.results / 'drive', 'run',
                                 load, workers=2)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(again['summary']['variants'], first['summary']['variants'])
        lenient = judges.run_judge('gpt_oss', self.tier2, self.tier1, self.results, self.results / 'drive', 'run',
                                   lambda: load(True))
        self.assertFalse(lenient['summary']['controls']['admitted'])
        judges.grade_with_generator(self.session, self.scale, self.tier2[1], 'run', self.results,
                                    self.results / 'drive')
        tier1_rows = {'main': read_json(self.tier1['main'][1] / 'benchmark_rows.json')}
        report = judges.build_report(self.results / 'drive', 'run', tier1_rows)
        self.assertEqual(report['panel_members'], ['gemma4'])
        self.assertEqual(set(report['panel']['variants']), set(judges.METHODS))
        self.assertIsNotNone(report['qwen'])
        places = [(e['place'], e['first'], e['second']) for e in report['agreement']]
        self.assertEqual(places, [('tier2', 'gemma4', 'gpt_oss'), ('tier2', 'qwen', 'panel'),
                                  ('main', 'qwen', 'gemma4'), ('main', 'qwen', 'gpt_oss')])
        page = demo.render_judges(json.loads(json.dumps(report)))
        for text in ('Gemma 4 31B', 'gpt-oss-120b', 'Điểm chung', 'Qwen (tự chấm)', 'Dùng', 'Loại', 'B3.1',
                     'Mức đồng ý giữa các bên chấm'):
            self.assertIn(text, page)
        self.assertIn('Chưa có mô hình chấm', demo.render_judges({**report, 'judges': {}}))

    def test_judge_verdict_names_the_side_and_a_mean_that_holds_zero(self):
        from colab.runtime import demo
        entry = {'sign_test_p': 0.004, 'better': 287, 'worse': 221, 'difference_ci': (-0.030, 0.029)}
        self.assertEqual(demo._judge_verdict(entry, 0.025), 'tốt hơn ở nhiều câu hơn, có ý nghĩa ở mức 0.025; '
                                                            'chênh lệch điểm trung bình chưa khác 0')
        self.assertEqual(demo._judge_verdict({**entry, 'better': 100, 'difference_ci': (-0.09, -0.02)}, 0.025),
                         'kém hơn ở nhiều câu hơn, có ý nghĩa ở mức 0.025')
        self.assertEqual(demo._judge_verdict({**entry, 'sign_test_p': 0.086}, 0.025), 'chưa có ý nghĩa ở mức 0.025')

    def test_tier2_answer_and_judge_notebooks_and_the_report_read_the_grades(self):
        from colab.build.make_notebook import JUDGES_NOTEBOOK, SCALE_ANSWERS_NOTEBOOK, make_judges, make_report, make_scale
        with tempfile.TemporaryDirectory() as temp:
            answers = json.loads(make_scale(Path(temp) / SCALE_ANSWERS_NOTEBOOK, stage='answers').read_text(encoding='utf-8'))
            graders = json.loads(make_judges(Path(temp) / JUDGES_NOTEBOOK).read_text(encoding='utf-8'))
            report = json.loads(make_report(Path(temp) / 'report.ipynb').read_text(encoding='utf-8'))
        for notebook, needed in ((answers, ("STAGE = 'answers'", 'scale_suite.answers(', 'judges.grade_with_generator(',
                                            'plan_drift(')),
                                 (graders, ('judges.run_judge(', 'judges.build_report(', 'shutil.rmtree('))):
            code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
            everything = json.dumps(notebook, ensure_ascii=False)
            for text in needed:
                self.assertIn(text, everything)
            self.assertFalse([c for c in code if 'print(' in c])
            self.assertFalse([c for c in everything if any(a <= ord(c) <= b for a, b in ICON_RANGES)])
            self.assertEqual(undefined_names(code), [])
        self.assertIn('render_judges(', json.dumps(report, ensure_ascii=False))


class CoverageTests(unittest.TestCase):
    def test_every_measurement_question_has_a_condition_and_every_condition_a_question(self):
        from colab.tier2 import disease_coverage
        report = disease_coverage.audit(ROOT)
        self.assertEqual(len(report['cases']), sum(len(gold_for(ROOT, s)) for s in ('test', 'cm_test', 'multi', 'multi2')))
        self.assertFalse([c['id'] for c in report['cases'] if not c['conditions']])
        for name in ('type2_diabetes', 'hypertension', 'dyslipidemia'):
            self.assertGreater(report['matrix'][name]['questions'], 10, name)
        self.assertFalse([n for n, item in report['inventory'].items() if item['chunks'] and not report['matrix'][n]['questions']])



# Quotes of a faithful claim judge for the positive probes, by position in JUDGE_PROBES.
PROBE_QUOTES = {0: JUDGE_PASSAGES[0], 1: JUDGE_PASSAGES[1], 2: 'Insulin mẫu A | 2 giờ | 24 giờ', 3: JUDGE_PASSAGES[3],
                11: JUDGE_PASSAGES[11]}
# A passage whose double negation the rules read as a conflict, beside two sentences on statins.
STOP = 'Không nên ngừng thuốc hạ huyết áp khi huyết áp đã về bình thường.'
CONTINUE = 'Khi huyết áp đã về bình thường vẫn cần tiếp tục dùng thuốc hạ huyết áp.'
HTN_DOC = {'citation_id': 4, 'chunk_id': 'c4', 'document_id': 'vn_moh_hypertension', 'source_label': 'Bộ Y tế',
           'title': 'Điều trị tăng huyết áp', 'language': 'vi', 'url': '', 'pages': [], 'regions': [],
           'text': STOP + ' Statin làm giảm cholesterol LDL. Statin có thể làm tăng nhẹ đường huyết.'}


class ProbeJudgeGenerator(FakeGenerator):
    """A claim judge that confirms the positive probes with their quotes and rejects the negatives; other claims get
    the verdict scripted in `answers` ({claim: (label, source, quote)}), else not_supported. `lenient` also confirms
    every negative probe from its own passage."""

    def __init__(self, answers=None, lenient=False, broken=False, loose_givens=False, segments=None, stitch=False,
                 missed_givens=(), **options):
        super().__init__(**options)
        self.answers, self.lenient, self.broken, self.judged = answers or {}, lenient, broken, []
        # `loose_givens` confirms every value-vs-threshold probe; `missed_givens` leaves those positives unconfirmed.
        self.loose_givens, self.missed_givens = loose_givens, set(missed_givens)
        # `segments` ({claim: verdict}) answers the reading that joins sentences; None leaves that reading unanswered.
        # `stitch` also confirms the negative segment probe from two sentences of its passage.
        self.segments, self.stitch = segments, stitch

    def generate(self, messages, reasoning='off', max_new_tokens=None):
        joined = messages[0]['content'] == JUDGE_SEGMENTS_SYSTEM
        if messages[0]['content'] != JUDGE_SYSTEM and not (joined and self.segments is not None):
            return super().generate(messages, reasoning, max_new_tokens)
        request = json.loads(messages[1]['content'])
        probes = [claim for claim, _ in JUDGE_PROBES]
        givens = [claim for claim, _, _ in GIVEN_PROBES]
        joins = [claim for claim, _ in SEGMENT_PROBES]
        verdicts = []
        for item in request['claims']:
            claim = item['claim']
            self.judged.append(claim)
            label, source, quote = (self.segments if joined else self.answers).get(claim, ('not_supported', 0, ''))
            if claim in joins:
                k = joins.index(claim)
                first, _, last = gate_sentences(SEGMENT_PASSAGES[k])
                if SEGMENT_PROBES[k][1] or self.stitch:
                    label, source, quote = 'supported', len(JUDGE_PASSAGES) + k + 1, f'{first} … {last}'
            elif claim in probes:
                k = probes.index(claim)
                if k in PROBE_QUOTES:
                    label, source, quote = 'supported', k + 1, PROBE_QUOTES[k]
                elif self.lenient:
                    label, source, quote = 'supported', k + 1, JUDGE_PASSAGES[k]
            elif claim in givens:
                k = givens.index(claim)
                if (GIVEN_PROBES[k][1] and k not in self.missed_givens) or self.lenient or self.loose_givens:
                    label, source, quote = 'supported', k + 1, GIVEN_PASSAGES[k]
            verdicts.append({'id': item['id'], 'label': label, 'source': source, 'quote': quote})
        text = 'không phải JSON' if self.broken else json.dumps({'verdicts': verdicts}, ensure_ascii=False)
        return {'raw_answer': text, 'reasoning_text': '', 'reasoning': reasoning, 'input_tokens': 10,
                'output_tokens': 10, 'stop_reason': 'eos', 'complete': True, 'seconds': 0.01}


class ClaimJudgeTests(unittest.TestCase):
    """The generator as claim judge: start-up probes, quotes found word for word, deterministic checks, scope."""

    PARAPHRASE = 'Kiểm tra HbA1c thì không phải nhịn đói.'

    def gate(self, generator):
        found = ClaimGate(FakeNLI())
        found.attach_judge(verify.GeneratorJudge(generator))
        return found

    def test_judge_is_attached_only_when_it_rejects_every_negative_probe(self):
        faithful = self.gate(ProbeJudgeGenerator())
        self.assertIsNotNone(faithful.judge)
        contract = faithful.contract['judge']
        self.assertEqual((contract['negatives_rejected'], contract['positives_confirmed']), (7, 5))
        self.assertTrue(faithful.identity()['claim_judge'])
        # The value-vs-threshold probes are asked apart: a judge that gets them wrong still judges other claims, but
        # never reads a claim that applies the question's values.
        self.assertTrue(faithful.reads_givens and faithful.identity()['judge_reads_givens'])
        loose = self.gate(ProbeJudgeGenerator(loose_givens=True))
        self.assertIsNotNone(loose.judge)
        self.assertFalse(loose.reads_givens)
        self.assertEqual([i['passed'] for i in loose.contract['judge']['givens']['items']],
                         [True, False, True, False, True, False])
        self.assertNotIn('judge_reads_givens', loose.identity())
        # One right comparison left unconfirmed still passes, as in the main contract; two do not.
        self.assertTrue(self.gate(ProbeJudgeGenerator(missed_givens=(0,))).reads_givens)
        self.assertFalse(self.gate(ProbeJudgeGenerator(missed_givens=(0, 2))).reads_givens)
        lenient = self.gate(ProbeJudgeGenerator(lenient=True))
        self.assertIsNone(lenient.judge)
        self.assertFalse(lenient.contract['judge']['passed'])
        self.assertNotIn('claim_judge', lenient.identity())
        broken = self.gate(ProbeJudgeGenerator(broken=True))
        self.assertIsNone(broken.judge)
        self.assertTrue(broken.contract['judge']['error'])
        self.assertIsNone(self.gate(FakeGenerator()).judge)

    def test_judge_joins_sentences_only_after_its_own_probes(self):
        joined = self.gate(ProbeJudgeGenerator(segments={}))
        self.assertTrue(joined.reads_segments and joined.identity()['judge_reads_segments'])
        items = joined.contract['judge']['segments']['items']
        self.assertEqual(len(items), len(JUDGE_PROBES) + len(SEGMENT_PROBES))
        self.assertTrue(all(i['passed'] for i in items[len(JUDGE_PROBES):]))
        # A judge that joins the subject of one sentence to the value of another keeps only its first reading.
        stitched = self.gate(ProbeJudgeGenerator(segments={}, stitch=True))
        self.assertIsNotNone(stitched.judge)
        self.assertFalse(stitched.reads_segments)
        self.assertNotIn('judge_reads_segments', stitched.identity())
        self.assertFalse(self.gate(ProbeJudgeGenerator()).reads_segments)

    def test_a_claim_two_separate_sentences_state_is_read_again_with_both(self):
        text = ('Tiêu chuẩn chẩn đoán dựa vào 1 trong 2 tiêu chí sau đây: '
                'a) Glucose huyết tương lúc đói ≥ 126 mg/dL (hay 7 mmol/L) hoặc: '
                'b) HbA1c ≥ 6,5% (48 mmol/mol). '
                'Chẩn đoán xác định nếu có 2 kết quả trên ngưỡng chẩn đoán ở 2 thời điểm khác nhau.')
        selection = evidence_selection([{**DOCS[0], 'title': '1.1. Chẩn đoán đái tháo đường', 'text': text}])
        question = 'Glucose huyết tương lúc đói 7,2 mmol/L ở hai ngày khác nhau đã đủ để chẩn đoán chưa?'
        claim = 'Glucose huyết tương lúc đói 7,2 mmol/L ở hai ngày khác nhau đã đủ để chẩn đoán đái tháo đường.'
        criterion, rule = 'a) Glucose huyết tương lúc đói ≥ 126 mg/dL (hay 7 mmol/L) hoặc:', gate_sentences(text)[-1]
        generator = ProbeJudgeGenerator(segments={claim: ('supported', 1, f'{criterion} … {rule}')})
        outcome = self.gate(generator).verify(question, question, claim, True, selection, review=True)
        found = outcome['claims'][0]
        self.assertEqual((found['status'], found['judge']['reading'], found['judge']['segments']),
                         ('supported', 'segments', 2))
        self.assertEqual(found['supporting_units'], [(1, 1), (1, 3)])
        self.assertEqual([c['stage'] for c in outcome['model_calls']], ['claim_judge', 'claim_judge_segments'])
        # Each joined part must be a whole sentence of the passage, its list letter and closing "hoặc" aside.
        for quote in ('Glucose huyết tương lúc đói ≥ 126 mg/dL … Chẩn đoán xác định nếu có 2 kết quả',
                      f'{criterion} … {rule} … {criterion} … {rule}'):
            result = {'label': 'supported', 'source': 1, 'quote': quote}
            record = ClaimGate._judge_record(gate.plan_claim(claim, claim, selection), result, selection,
                                             segments=True)
            self.assertEqual(record['failures'], ['quote_not_in_source'])
        # Without the joined reading the same quote is no quote of the passage.
        result = {'label': 'supported', 'source': 1, 'quote': f'{criterion} … {rule}'}
        self.assertEqual(ClaimGate._judge_record(gate.plan_claim(claim, claim, selection), result,
                                                 selection)['failures'], ['quote_not_in_source'])
        # A source sentence that itself holds an ellipsis is still found as one quote.
        dotted = evidence_selection([{**DOCS[0], 'text': 'Ngừng hút thuốc kể cả nhai, ăn… cũng như tránh khói thuốc.'}])
        self.assertEqual(locate_quote('nhai, ăn… cũng như tránh khói thuốc', dotted[0]), [0])

    def test_quotes_are_found_word_for_word_across_punctuation_and_lines(self):
        doc = evidence_selection([TABLE])[0]
        row = [u['index'] for u in doc['units'] if u['kind'] == 'table_row']
        self.assertEqual(locate_quote('mạnh khỏe | cơ sở để chọn lựa: còn sống lâu', doc), row)
        self.assertEqual(locate_quote('Tình trạng sức khỏe Mạnh khỏe Cơ sở để chọn lựa Còn sống lâu.', doc), row)
        self.assertIsNone(locate_quote('Tình trạng sức khỏe: Yếu | Cơ sở để chọn lựa: Còn sống lâu', doc))
        self.assertIsNone(locate_quote('Mạnh khỏe', doc))
        text = evidence_selection(DOCS)[0]
        self.assertEqual(len(locate_quote('trong 2 đến 3 tháng. Xét nghiệm HbA1c không cần', text)), 2)

    def test_judge_confirms_a_paraphrase_the_rules_leave_unconfirmed(self):
        selection = evidence_selection(DOCS)
        quote = 'Xét nghiệm HbA1c không cần nhịn ăn.'
        generator = ProbeJudgeGenerator({self.PARAPHRASE: ('supported', 1, quote)})
        rules = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, self.PARAPHRASE + ' [1]', True, selection, review=True)
        self.assertEqual(rules['claims'][0]['status'], 'unconfirmed')
        outcome = self.gate(generator).verify(QUESTION, QUESTION, self.PARAPHRASE + ' [1]', True, selection, review=True)
        claim = outcome['claims'][0]
        self.assertEqual((claim['status'], claim['path'], claim['rule'], claim['supporting_citations']),
                         ('supported', 'judge', 'judge_quoted_support', [1]))
        unit = next(u for u in selection[0]['units'] if u['text'] == quote)
        self.assertEqual(claim['supporting_units'], [(1, unit['index'])])
        self.assertEqual(claim['direct']['label'], 'not_supported')
        self.assertEqual(outcome['state'], 'verified_answer')
        self.assertIn('claim_judge', [c['stage'] for c in outcome['model_calls']])
        evidence = outcome['review']['blocks'][0]['sentences'][0]['evidence']
        self.assertEqual([e['text'] for e in evidence], [quote])

    def test_judge_verdicts_count_only_with_a_true_quote_and_the_claims_numbers(self):
        selection = evidence_selection(DOCS)
        wrong_quote = ProbeJudgeGenerator({self.PARAPHRASE: ('supported', 1, 'Xét nghiệm HbA1c không cần ăn sáng.')})
        claim = self.gate(wrong_quote).verify(QUESTION, QUESTION, self.PARAPHRASE + ' [1]', True, selection,
                                              review=True)['claims'][0]
        self.assertEqual((claim['status'], claim['judge']['failures']), ('unconfirmed', ['quote_not_in_source']))
        # A number of the claim must stand in the quoted units, not elsewhere in the passage.
        claim = 'Xét nghiệm HbA1c làm 3 tháng một lần và không cần nhịn ăn.'
        result = {'label': 'supported', 'source': 1, 'quote': 'Xét nghiệm HbA1c không cần nhịn ăn.'}
        record = ClaimGate._judge_record(gate.plan_claim(claim, claim, selection), result, selection)
        self.assertEqual((record['accepted'], record['failures']), (False, ['number_not_in_premise']))
        # A bare list is read as the verdict list; a claim the response leaves out is not supported.
        self.assertEqual(verify.judge_verdicts('```json\n[{"id": 1}]\n```'), [{'id': 1}])
        partial = types.SimpleNamespace(generate=lambda messages, **_: {
            'raw_answer': '[{"id": 2, "label": "supported", "source": 1, "quote": "HbA1c không cần nhịn ăn"}]',
            'complete': True})
        found = verify.GeneratorJudge(partial).support(verify.judge_sources(selection), ['ý một', 'ý hai'])
        self.assertEqual([f['label'] for f in found], ['not_supported', 'supported'])
        self.assertTrue(found[0]['missing'])
        # A supported verdict naming two passages, an object or no quote is an invalid response, read as a failed call.
        for verdict in ({'source': [1, 2], 'quote': 'HbA1c không cần nhịn ăn'}, {'source': {'id': 1}, 'quote': 'x y z'},
                        {'source': 1.0, 'quote': 'HbA1c không cần nhịn ăn'}, {'source': 1}):
            answer = json.dumps([{'id': 1, 'label': 'supported', **verdict}], ensure_ascii=False)
            broken = types.SimpleNamespace(generate=lambda messages, answer=answer, **_: {'raw_answer': answer,
                                                                                         'complete': True})
            with self.assertRaises(ValueError):
                verify.GeneratorJudge(broken).support(verify.judge_sources(selection), ['ý một'])
        failing = self.gate(ProbeJudgeGenerator())
        failing.judge.generator.broken = True
        claim = failing.verify(QUESTION, QUESTION, self.PARAPHRASE + ' [1]', True, selection, review=True)['claims'][0]
        self.assertEqual((claim['status'], claim['judge']['status']), ('unconfirmed', 'failed'))

    def test_judge_reads_only_unconfirmed_claims_and_prose_conflicts(self):
        selection = evidence_selection(DOCS)
        generator = ProbeJudgeGenerator()
        judged = self.gate(generator)
        generator.judged.clear()
        judged.verify(QUESTION, QUESTION, VERIFIED, True, selection, review=True)
        self.assertEqual(generator.judged, [])
        plan = {'binding': {'status': 'not_table'}, 'premises': []}
        unconfirmed = {'label': 'not_supported', 'supporting_citations': [], 'reason': 'claim_not_verified'}
        differs = {**unconfirmed, 'nearest': {'relation': 'differs'}}
        self.assertEqual(ClaimGate._judgeable(plan, unconfirmed), 'confirm')
        self.assertEqual(ClaimGate._judgeable(plan, differs), 'dispute')
        # A quoted table row is read without its columns, so table conflicts stay with the rules.
        self.assertIsNone(ClaimGate._judgeable({**plan, 'binding': {'status': 'bound'}}, differs))
        self.assertIsNone(ClaimGate._judgeable(plan, {**differs, 'reason': 'conflict_disputed'}))
        self.assertIsNone(ClaimGate._judgeable(plan, {**unconfirmed, 'reason': 'foreign_script'}))
        self.assertIsNone(ClaimGate._judgeable(plan, {**differs, 'reason': 'foreign_script'}))
        self.assertIsNone(ClaimGate._judgeable({**plan, 'binding': {'status': 'unbound'}}, unconfirmed))
        self.assertIsNone(ClaimGate._judgeable(plan, {**unconfirmed, 'label': 'contradicted', 'reason': None}))

    def test_judge_disputes_a_conflict_only_down_to_unconfirmed(self):
        selection = evidence_selection([DOCS[0], {**HTN_DOC, 'text': STOP}])
        answer = f'Xét nghiệm HbA1c không cần nhịn ăn [1].\n{CONTINUE} [4]'
        rules = ClaimGate(FakeNLI()).verify(QUESTION, QUESTION, answer, True, selection, review=True)
        self.assertEqual([c['status'] for c in rules['claims']], ['supported', 'conflict'])
        generator = ProbeJudgeGenerator({CONTINUE: ('supported', 4, STOP)})
        outcome = self.gate(generator).verify(QUESTION, QUESTION, answer, True, selection, review=True)
        claim = outcome['claims'][1]
        self.assertEqual((claim['status'], claim['failure'], claim['supporting_citations']),
                         ('unconfirmed', 'conflict_disputed', []))
        self.assertEqual((claim['direct']['label'], claim['judge']['accepted'], claim['nearest']['relation']),
                         ('not_supported', True, 'differs'))
        # The quoted sentence is the one the rules read as differing, so it is shown once.
        evidence = outcome['review']['blocks'][1]['sentences'][0]['evidence']
        self.assertEqual([e['text'] for e in evidence], [STOP])
        # A confirmation keeps every blocking check: the same quote does not support an unconfirmed claim.
        record = ClaimGate._judge_record(gate.plan_claim(CONTINUE, CONTINUE, selection),
                                         {'label': 'supported', 'source': 4, 'quote': STOP}, selection)
        self.assertEqual(record['failures'], ['polarity_flipped'])

    def test_a_contradicted_verdict_keeps_the_conflict_and_a_quote_elsewhere_is_shown_beside_it(self):
        selection = evidence_selection([HTN_DOC])
        claim = 'Statin làm tăng cholesterol LDL.'
        kept = self.gate(ProbeJudgeGenerator({claim: ('contradicted', 0, '')})).verify(
            claim, claim, claim + ' [4]', True, selection, review=True)['claims'][0]
        self.assertEqual((kept['status'], kept['judge']['label'], kept['judge']['accepted']),
                         ('conflict', 'contradicted', False))
        # A judge misreading the sentence beside it is what the start-up probes guard against; both passages show.
        misread = 'Statin có thể làm tăng nhẹ đường huyết.'
        outcome = self.gate(ProbeJudgeGenerator({claim: ('supported', 4, misread)})).verify(
            claim, claim, claim + ' [4]', True, selection, review=True)
        sentence = outcome['review']['blocks'][0]['sentences'][0]
        self.assertEqual((sentence['status'], sentence['reason']), ('unconfirmed', 'conflict_disputed'))
        self.assertEqual([(e.get('relation'), e['text']) for e in sentence['evidence']],
                         [(None, 'Statin làm giảm cholesterol LDL.'), ('quoted', misread)])
        html = demo.render_result({**result_for(annotated_display(outcome, selection, [HTN_DOC])),
                                   'documents': [HTN_DOC]})
        for shown in ('Đoạn nguồn nêu khác', 'Câu nguồn Qwen trích', 'hai cách đọc không thống nhất'):
            self.assertIn(shown, html)


if __name__ == '__main__':
    unittest.main(verbosity=2)
