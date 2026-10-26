"""Explicit source scope: a question naming one source searches only that source."""
import re
import unicodedata
from urllib.parse import urlparse

# Scope name and the way a question names it. A year after "Bộ Y tế" names one guideline: the Ministry has four
# documents in the corpus (2010, 2014, 2019, 2020), and their IDs end with the year.
NAMES = (('niddk', r'\bniddk\b'), ('nhlbi', r'\bnhlbi\b'), ('vn_moh', 'bộ y tế'))
HOSTS = {'niddk': 'niddk.nih.gov', 'nhlbi': 'nhlbi.nih.gov'}
MOH_YEARS = ('2010', '2014', '2019', '2020')
SCOPES = {None, *(name for name, _ in NAMES), *(f'vn_moh_{year}' for year in MOH_YEARS)}
MOH_YEAR = re.compile(r'bộ y tế(?:\s+năm)?\s+(\d{4})(?!\d)')


def requested_source(question):
    text = unicodedata.normalize('NFC', question).casefold().strip()
    # Deliberately conservative: ambiguous/exclusion/comparison requests keep all sources.
    if re.search(r'không\s+(?:dùng|sử dụng|theo|lấy)|ngoại trừ|so sánh.*(?:niddk|nhlbi|bộ y tế)', text):
        return None
    named = [name for name, pattern in NAMES if re.search(pattern, text)]
    if len(named) != 1:
        return None
    if not re.match(r'^(?:theo\b|trong\b|tài liệu\b|chỉ đối chiếu\b)', text):
        return None
    if named[0] == 'vn_moh':
        year = MOH_YEAR.search(text)
        if year and year.group(1) in MOH_YEARS:
            return f'vn_moh_{year.group(1)}'
    return named[0]


def filter_source(ranked, chunks_by_id, scope):
    if scope not in SCOPES:
        raise ValueError('Unsupported source scope')

    def match(cid):
        if scope is None:
            return True
        c = chunks_by_id[cid]
        if scope in HOSTS:
            host = (urlparse(c['source_url']).hostname or '').lower()
            return host == HOSTS[scope] or host.endswith('.' + HOSTS[scope])
        if scope == 'vn_moh':
            return c['document_id'].startswith('vn_moh_')
        return c['document_id'].startswith('vn_moh_') and c['document_id'].endswith(scope[len('vn_moh'):])
    return [hit for hit in ranked if match(hit['chunk_id'])]
