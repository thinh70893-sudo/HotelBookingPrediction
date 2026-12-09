import io, hashlib
from pathlib import Path
import pandas as pd
from .data_dictionary import FIELDS


def read_csv_bytes(raw: bytes, sep=',', encoding='utf-8-sig'):
    if not raw: raise ValueError('Tệp CSV rỗng.')
    df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding=encoding, low_memory=False, on_bad_lines='error')
    if df.empty: raise ValueError('CSV không có bản ghi.')
    if len(df.columns)<2: raise ValueError('Chỉ đọc được một cột. Hãy kiểm tra dấu phân cách.')
    return df


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def schema_report(df):
    return {'missing': [c for c in FIELDS if c not in df.columns],
            'extra': [c for c in df.columns if c not in FIELDS],
            'target': 'is_canceled' in df.columns}
