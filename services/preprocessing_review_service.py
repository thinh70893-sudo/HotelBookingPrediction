"""Menu 02 review: prepare full CSVs privately, then publish the exact reviewed files.

Temporary drafts are outside the CLEAN_* catalog, and their split is shared by
all variants. Only confirmation publishes a version. No changes to training.
"""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from config.settings import ROOT
from core.data.data_dictionary import PRIVATE
from services.dataset_service import save_pair, load_pair, csv_catalog, digest, read_csv
from services.model_storage import write_json
from services.transform_export_service import VARIANTS, LABELS, selected_variants, export_variants


def review_choices(encoding=False, scaling=False, leak_selection=()):
    choices={'clean36':'Clean 36','clean34':'Clean 34'}
    if len(leak_selection)==1:choices['clean35']='Clean 35 (bổ sung)'
    choices.update({k:LABELS[k] for k in selected_variants(encoding,scaling)})
    return choices


class ReviewExport:
    """Session-owned, disk-backed draft; full files, bounded page memory."""
    def __init__(self, raw, clean, config, actions, log, source_name, source_sha,
                 leak_selection, encoding=False, scaling=False, root=None, split_root=None):
        self.root=Path(root or ROOT/'data'/'processed')
        self.split_root=Path(split_root or ROOT/'data'/'splits')
        self.root.mkdir(parents=True,exist_ok=True)
        self._temp=tempfile.TemporaryDirectory(prefix='.review_',dir=self.root)
        self.work=Path(self._temp.name)
        self.raw=raw
        self.choices=review_choices(encoding,scaling,leak_selection)
        self.variants={}
        self._info=None
        self._base=None
        self._published=None
        self.closed=False
        try:
            # Internal draft only: the reviewed flag is checked again before
            # publishing. Existing validation, cleaning and export logic is reused.
            self.folder=save_pair(raw,clean,config,actions,log,source_name,source_sha,True,
                                  root=self.work,leak_selection=leak_selection,
                                  split_root=self.work/'splits',materialize=True)
            self.meta=json.loads((self.folder/'dataset_metadata.json').read_text(encoding='utf-8'))
            self._entries={e['kind']:e for e in csv_catalog(self.folder)}
            self.row_ids=pd.read_csv(self.folder/'row_ids.csv')['STT gốc'].to_numpy(dtype='int64')
        except Exception:
            self.close();raise

    def close(self):
        if not self.closed:
            self._temp.cleanup();self.closed=True
            self._base=None;self._published=None;self.raw=None

    def ready(self, kind):
        return not self.closed and (kind in self._entries or kind in self.variants)

    def entry(self, kind):
        if not self.ready(kind):raise ValueError('CSV chưa được chuẩn bị để xem.')
        return self._entries[kind] if kind in self._entries else {'kind':kind,**self.variants[kind]}

    def ensure(self, kinds):
        if self.closed:raise ValueError('Phiên xem trước đã đóng.')
        requested=set(kinds)
        if not requested<=set(self.choices):raise ValueError('CSV không thuộc danh sách đã chọn.')
        pending=[k for k in self.choices if k in requested and not self.ready(k)]
        if not pending:return
        if self._base is None:
            _,self._base,_,self._cfg=load_pair(self.folder)
            if self.meta.get('published_cleaning'):
                self._published=read_csv(self.folder/self._entries['clean34']['filename'])
                self._published.index=self._base.index
        enc=any(VARIANTS[k][1] for k in pending)
        scale=any(VARIANTS[k][2] for k in pending)
        with tempfile.TemporaryDirectory(prefix='variant_',dir=self.work) as tmp:
            tmp=Path(tmp)
            new=export_variants(tmp,self.raw,self._base,self.meta,self._cfg['config'],
                                self._cfg['cleaning_actions'],enc,scale,
                                split_root=self.work/'splits',published=self._published,
                                only_kinds=pending)
            info=json.loads((tmp/'transform_metadata.json').read_text(encoding='utf-8'))
            if self._info is not None:
                for field in ('source_hash','split_id','fit_hash','fit_rows','settings'):
                    if info[field]!=self._info[field]:raise ValueError('Bộ chia xem trước không nhất quán.')
                with np.load(self.folder/'transform_fit_ids.npz',allow_pickle=False) as a, np.load(tmp/'transform_fit_ids.npz',allow_pickle=False) as b:
                    if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):raise ValueError('STT tập Fit không nhất quán.')
                for field in ('category_columns','scaling_statistics'):
                    previous=self._info[field]
                    if any(previous[k]!=info[field][k] for k in previous.keys() & info[field].keys()):raise ValueError('Tham số biến đổi không nhất quán.')
                    info[field]={**previous,**info[field]}
            else:
                os.replace(tmp/'transform_fit_ids.npz',self.folder/'transform_fit_ids.npz')
            for v in new.values():os.replace(tmp/v['filename'],self.folder/v['filename'])
            self.variants.update(new)
            self._info={**info,'variants':dict(self.variants)}

    def columns(self, kind):
        entry=self.entry(kind)
        return entry.get('column_names') or pd.read_csv(self.folder/entry['filename'],nrows=0).columns.tolist()

    def filter_positions(self, kind, column, text):
        """Only the requested filter column is loaded, never the full wide CSV."""
        entry=self.entry(kind)
        if not text or column=='(Không lọc)':return None
        if column=='STT gốc':
            try:return np.flatnonzero(self.row_ids==int(text.strip()))
            except ValueError:return np.empty(0,dtype='int64')
        if column in PRIVATE or column not in self.columns(kind):raise ValueError('Cột lọc không hợp lệ.')
        values=pd.read_csv(self.folder/entry['filename'],usecols=[column],low_memory=False,float_precision='round_trip')[column]
        return np.flatnonzero(values.astype('string').fillna('(Thiếu)').str.contains(text,case=False,regex=False,na=False).to_numpy(dtype=bool))

    def page(self, kind, page, size, columns=None, positions=None):
        entry=self.entry(kind);available=self.columns(kind);columns=list(columns or available)
        if not set(columns)<=set(available) or page<1 or size<1:raise ValueError('Cấu hình trang không hợp lệ.')
        count=entry['rows'] if positions is None else len(positions)
        start=(page-1)*size;stop=min(start+size,count)
        wanted=np.arange(start,stop,dtype='int64') if positions is None else np.asarray(positions[start:stop],dtype='int64')
        if not len(wanted):return pd.DataFrame(columns=columns)
        blocks=[];offset=0
        with pd.read_csv(self.folder/entry['filename'],usecols=columns,chunksize=max(1000,size),low_memory=False,float_precision='round_trip') as reader:
            for chunk in reader:
                end=offset+len(chunk)
                matched=wanted[(wanted>=offset)&(wanted<end)]
                if len(matched):
                    part=chunk.iloc[matched-offset][columns].copy()
                    part.index=self.row_ids[matched]-1;blocks.append(part)
                if end>wanted[-1]:break
                offset=end
        result=pd.concat(blocks) if blocks else pd.DataFrame(columns=columns)
        if len(result)!=len(wanted):raise ValueError('Số dòng xem trước không khớp CSV.')
        return result

    def publish(self, reviewed, private):
        if self.closed:raise ValueError('Phiên xem trước đã đóng.')
        if not(reviewed and private):raise ValueError('Cần xác nhận kết quả và đồng ý lưu CSV nội bộ.')
        self.ensure(self.choices)
        meta=dict(self.meta)
        expected=dict(meta['files'])
        expected.update({v['filename']:v['sha256'] for v in self.variants.values()})
        for name,sha in expected.items():
            if digest(self.folder/name)!=sha:raise ValueError('CSV hoặc hồ sơ xem trước đã thay đổi: '+name)
        if self._info is not None:
            write_json(self.folder/'transform_metadata.json',self._info)
            meta['variants']=dict(self.variants)
            expected.update({name:digest(self.folder/name) for name in ('transform_metadata.json','transform_fit_ids.npz')})
        meta['files']=expected
        write_json(self.folder/'dataset_metadata.json',meta)
        # Preserve the exact split used for preview, instead of learning again.
        self.split_root.mkdir(parents=True,exist_ok=True)
        for p in (self.work/'splits').glob('SPLIT_*'):
            dst=self.split_root/p.name
            if dst.exists():
                if any(not (dst/f.name).is_file() or digest(dst/f.name)!=digest(f) for f in p.iterdir()):raise ValueError('Hồ sơ bộ chia đã tồn tại nhưng không khớp.')
            else:os.replace(p,dst)
        final=self.root/self.folder.name
        if final.exists():raise ValueError('Mã phiên bản CSV đã tồn tại.')
        os.replace(self.folder,final)
        self.close()
        return final
