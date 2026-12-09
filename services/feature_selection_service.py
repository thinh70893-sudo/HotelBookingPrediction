"""Local, immutable feature selection configurations; no raw rows or identifiers."""
import json,os,uuid,re
from pathlib import Path
from datetime import datetime,timezone
from config.settings import ROOT
from services.model_storage import write_json

def save_plan(plan,root=None):
    base=Path(root or ROOT/'data'/'feature_selections');base.mkdir(parents=True,exist_ok=True)
    rid='FEATURE_'+uuid.uuid4().hex[:12];final=base/(rid+'.json');tmp=base/('.tmp_'+rid)
    try:
        write_json(tmp,{**plan,'selection_id':rid,'saved_at':datetime.now(timezone.utc).isoformat()});os.replace(tmp,final)
    finally:tmp.unlink(missing_ok=True)
    return rid

def load_plan(rid,root=None):
    if not re.fullmatch(r'FEATURE_[0-9a-f]{12}',rid):raise ValueError('Mã lựa chọn không hợp lệ.')
    p=Path(root or ROOT/'data'/'feature_selections')/(rid+'.json')
    if p.is_symlink():raise ValueError('Liên kết không hợp lệ.')
    plan=json.loads(p.read_text(encoding='utf-8'))
    if plan['selection_id']!=rid:raise ValueError('Mã lựa chọn không khớp.')
    return plan

def list_plans(root=None):
    out=[]
    for p in sorted(Path(root or ROOT/'data'/'feature_selections').glob('FEATURE_*.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        try:out.append(load_plan(p.stem,root))
        except (ValueError,OSError,KeyError):continue
    return out
