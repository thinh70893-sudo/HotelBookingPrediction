"""Read experiments safely, persist comparison snapshots atomically."""
from pathlib import Path
from datetime import datetime,timezone
import os,uuid,shutil,json
from config.settings import ROOT
from services.history_service import read_run,run_path,REQUIRED
from services.model_storage import write_json
from core.comparison.compatibility import compatibility
from core.comparison.metrics_comparison import metrics_table,configurations,performance_table,gaps
from core.comparison.prediction_comparison import paired_predictions,pairwise
from core.comparison.ranking import rank_models

def build_comparison(ids,root=None,feature_selection=False,mode=None):
    # None preserves the legacy API automatic A/B detection. UI explicitly chooses mode.
    mode=mode or ('features' if feature_selection else 'auto')
    if mode not in ('auto','performance','controlled_algorithm','cleaning','leakage','features'):raise ValueError('Loại so sánh không hợp lệ.')
    runs=[];sizes={}
    for rid in ids:
        p=run_path(rid,root)
        if any(not (p/f).is_file() or (p/f).is_symlink() for f in REQUIRED):raise ValueError(f'{rid}: thiếu file hoặc liên kết không hợp lệ.')
        r=read_run(rid,root);r.pop('test_examples',None);runs.append(r);sizes[rid]=(p/'pipeline.joblib').stat().st_size
    status,checks=compatibility(runs,controlled=mode=='controlled_algorithm')
    out={'mode':mode,'ids':list(ids),'status':status,'checks':checks,'created_at':datetime.now(timezone.utc).isoformat(),'runs':runs}
    if status=='invalid':return out
    out.update(metrics=metrics_table(runs),configuration=configurations(runs),performance=performance_table(runs,sizes))
    out['gaps']=gaps(out['metrics'])
    from core.comparison.research import compare_pair,compare_features
    from core.training.experiment_policy import eligible_for_prediction
    research=compare_features(runs) if mode=='features' else compare_pair(runs) if mode in ('auto','cleaning','leakage') else None
    if mode in ('cleaning','leakage','features') and (research is None or research['kind']!=mode):
        research={'kind':mode,'valid':False,'errors':['Cần chọn đúng cặp thực nghiệm A/B tương ứng.']}
    if research is not None:out['research']=research
    if any(not eligible_for_prediction(r['metadata']) for r in runs) or research is not None:
        out['status']='reference';status='reference'
    if status=='comparable':
        out['paired']={part:paired_predictions(runs,status,part) for part in ('test','validation')}
        out['pairwise'],out['disagreement']=pairwise(out['paired']['test'],ids)
    return out

def save_comparison(result,name,criterion='F1-score',notes='',root=None,diagnostics=None):
    if result['status']=='invalid':raise ValueError('Không lưu kết quả không hợp lệ.')
    if not name.strip():raise ValueError('Nhập tên lần so sánh.')
    base=Path(root or ROOT/'saved_comparisons');base.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc);rid='CMP_'+now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8];tmp=base/('.tmp_'+rid);tmp.mkdir()
    try:
        recommendation={'criterion':criterion,'partition':'Validation','recommended_run_ids':[],'unique_winner':None,'status':result['status']}
        if result['status']=='comparable':
            rank,recommendation=rank_models(result['metrics'],result['status'],criterion);write_json(tmp/'ranking.json',rank.to_dict('records'))
            for part,f in result['paired'].items():f.to_csv(tmp/('predictions_comparison.csv' if part=='test' else 'validation_comparison.csv'),index=False,encoding='utf-8-sig')
            result['pairwise'].to_csv(tmp/'pairwise.csv',index=False,encoding='utf-8-sig')
        else:write_json(tmp/'ranking.json',[])
        research=result.get('research')
        if research and research['valid']:
            research['delta'].to_csv(tmp/'research_delta.csv',index=False,encoding='utf-8-sig');research['counts'].to_csv(tmp/'research_pairwise.csv',index=False,encoding='utf-8-sig')
            for part,frame in research['paired'].items():frame.to_csv(tmp/f'research_{part}.csv',index=False,encoding='utf-8-sig')
            write_json(tmp/'research_metadata.json',{k:v for k,v in research.items() if k not in ('delta','paired','counts')})
        write_json(tmp/'recommendation.json',recommendation)
        write_json(tmp/'metadata.json',{'comparison_id':rid,'name':name.strip(),'notes':notes,'saved_at':now.isoformat(),'compared_at':result['created_at'],'status':result['status'],'criterion':criterion,'mode':result.get('mode','auto'),'schema_version':1})
        write_json(tmp/'selected_models.json',[{'run_id':r['metadata']['run_id'],'name':r['metadata']['name'],'algorithm':r['metadata']['algorithm'],'dataset_hash':r['metadata']['dataset_hash'],'split_hashes':r['metadata']['split_hashes']} for r in result['runs']])
        write_json(tmp/'compatibility.json',result['checks'].to_dict('records'))
        for k,filename in [('configuration','configuration_comparison.csv'),('metrics','metrics_comparison.csv'),('performance','performance.csv'),('gaps','generalization_gaps.csv')]:result[k].to_csv(tmp/filename,index=False,encoding='utf-8-sig')
        import pandas as pd
        from core.comparison.diagnostics import roc_points
        auc_rows=[]
        for run in result['runs']:
            for part in ('validation','test','train'):
                roc=roc_points(run,part)
                if roc is not None:auc_rows.append({'Mã':run['metadata']['run_id'],'Tập':part,'ROC-AUC':roc[1]})
        if auc_rows:pd.DataFrame(auc_rows).to_csv(tmp/'roc_auc.csv',index=False,encoding='utf-8-sig')
        # Preserve the original ROC figure and evaluation-cohort warnings.
        from core.comparison.evaluation_charts import roc_figure
        from core.comparison.compatibility import same_row_origin
        import plotly.io as pio
        entries=[(f"{i+1}. {r['metadata']['algorithm']} · {r['metadata']['name']}",r) for i,r in enumerate(result['runs'])]
        reference={}
        for title,part in [('Validation','validation'),('Testing','test'),('Training','train')]:
            base_run=result['runs'][0]
            def actual(run):
                z=run['predictions'];return z.loc[z.partition.eq(part)].set_index('row_id').y_true.sort_index()
            common=all(same_row_origin(base_run['metadata'],r['metadata']) and actual(base_run).equals(actual(r)) for r in result['runs'][1:])
            reference[title]=not common or (result['status']!='comparable' and not (result.get('research') or {}).get('valid'))
            fig,summary,points=roc_figure(entries,title)
            if not points.empty:pio.write_json(fig,tmp/f'roc_{part}.json')
        write_json(tmp/'roc_reference.json',reference)
        imp=(diagnostics or {}).get('importance')
        if imp is not None:
            imp.to_csv(tmp/'feature_importance.csv',index=False,encoding='utf-8-sig')
            write_json(tmp/'feature_importance_metadata.json',diagnostics['importance_info'])

        for k,filename in [('latency','latency.csv'),('learning','learning_curve.csv')]:
            frame=(diagnostics or {}).get(k)
            if frame is not None:frame.to_csv(tmp/filename,index=False,encoding='utf-8-sig')
        os.replace(tmp,base/rid)
    except Exception:shutil.rmtree(tmp,ignore_errors=True);raise
    return rid

def list_comparisons(root=None):
    base=Path(root or ROOT/'saved_comparisons');out=[]
    for p in sorted(base.glob('CMP_*/metadata.json'),reverse=True):
        try:
            m=json.loads(p.read_text(encoding='utf-8'))
            if m['comparison_id']==p.parent.name:out.append(m)
        except (OSError,ValueError,KeyError):continue
    return out
