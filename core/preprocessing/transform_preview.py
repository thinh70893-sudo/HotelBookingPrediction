"""Read-only preview of the same sklearn transformers used by Menu 04.

The preview uses a temporary default Fit partition, never persists a learned
transformer or changes the working CSV, and excludes target, PII and leakage.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from core.training.engine import BLOCKED, partition
from core.training.pipeline import build_pipeline, categorical
from core.data.data_dictionary import REVIEW


def preview_transform(df, config, actions=(), kind='encoding', sample_rows=10):
    if kind not in ('encoding', 'scaling'):
        raise ValueError('Bước xem trước không hợp lệ.')
    if not isinstance(sample_rows, int) or not 1 <= sample_rows <= 50:
        raise ValueError('Số dòng xem trước phải từ 1 đến 50.')
    # Fixed, demonstrative split; never persisted or reused for official training.
    split = partition(df, test_ratio=.2, validation_ratio=.2, seed=42, grouped=True)
    features = [c for c in df if c not in BLOCKED]
    fit = df.iloc[split['fit']][features]
    sample = fit.head(sample_rows)
    cfg = {k: v for k, v in (config or {}).items() if k not in ('encoding', 'scaling')}
    pipeline, _ = build_pipeline(features, 'Logistic Regression', {}, cfg, actions)
    transformers = pipeline.named_steps['preprocess'].transformers
    details, before, after, output_count = [], {}, {}, 0
    for _, transformer, columns in transformers:
        c = columns[0]
        cat = categorical(c)
        if kind == 'scaling' and cat:
            continue
        if kind == 'encoding' and not cat:
            output_count += 1
            continue
        fitted = clone(transformer).fit(fit[[c]])
        previous = sample[[c]]
        for _, step in fitted.steps[:-1]:
            previous = step.transform(previous)
        result = fitted.steps[-1][1].transform(previous)
        ids = sample.index + 1
        scope = 'Cần xác minh thời điểm' if c in REVIEW else 'Ứng viên đầu vào'
        before[c] = pd.DataFrame({'STT gốc': ids, 'Giá trị CSV': sample[c].to_numpy(), 'Đầu vào phép biến đổi': np.asarray(previous).reshape(-1)})
        if kind == 'encoding':
            enc = fitted.named_steps['encode']
            names = enc.get_feature_names_out([c])
            output_count += len(names)
            details.append({'Thuộc tính': c, 'Phạm vi': scope, 'Số danh mục trên Fit': len(names), 'Cột trước': 1, 'Cột sau': len(names)})
            # Only densify the small preview; full Fit is never expanded to a dense table.
            values = result.toarray() if hasattr(result, 'toarray') else result
            after[c] = pd.DataFrame(values.astype(int), columns=names).assign(**{'STT gốc': ids})[['STT gốc', *names]]
        else:
            scaler = fitted.named_steps['scale']
            details.append({'Thuộc tính': c, 'Phạm vi': scope, 'Trung bình Fit (μ)': float(scaler.mean_[0]), 'Độ lệch chuẩn Fit (σ)': float(np.sqrt(scaler.var_[0])), 'Hệ số chia thực tế': float(scaler.scale_[0])})
            after[c] = pd.DataFrame({'STT gốc': ids, 'Giá trị chuẩn hóa': np.asarray(result).reshape(-1)})
    return {'kind': kind, 'fit_rows': len(fit), 'sample_rows': len(sample), 'features': len(features),
            'output_count': output_count if kind == 'encoding' else None,
            'details': pd.DataFrame(details), 'before': before, 'after': after}
