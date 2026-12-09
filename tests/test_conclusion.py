import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from config.settings import DATA_FILE
from core.training.engine import train_experiment,frame_hash
from core.selection.analysis import importance
from core.comparison.diagnostics import roc_points
from services.model_storage import save_run
from services.comparison_service import build_comparison,save_comparison
from services.best_model_service import verified_comparison,verify_candidate,activate
from services.conclusion_service import load_conclusion,_configuration,FEATURE,MEAN
from services.prediction_service import open_model,verify_saved_partition,save_prediction
from services.model_storage import write_json

class ConclusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=Path(cls.tmp.name); cls.models=cls.root/'models';cls.comps=cls.root/'comps'
        df=pd.read_csv(DATA_FILE,low_memory=False);features=['hotel','lead_time','adults','children','previous_cancellations','reserved_room_type']
        cls.df=df;source={'kind':'raw','name':DATA_FILE.name}
        a=train_experiment(df,features,'Logistic Regression',{'max_iter':500},sample_limit=1500,source=source)
        b=train_experiment(df,features,'Decision Tree',{'max_depth':5},sample_limit=1500,shared_ids=a['ids'],source=source)
        for r in (a,b):r['metadata']['feature_selection']={'mode':'top','k':len(features),'method':'Pearson'}
        ids=[save_run(r,r['metadata']['algorithm'],root=cls.models) for r in (a,b)]
        cid=save_comparison(build_comparison(ids,cls.models,mode='performance'),'Conclusion test',root=cls.comps)
        cls.ctx=verified_comparison(cid,cls.models,cls.comps);cls.rid=cls.ctx['recommendation']['recommended_run_ids'][0]
        cls.c=verify_candidate(cls.ctx,cls.rid,cls.models)
        cls.pi=importance(cls.c['run'],cls.c['run']['pipeline'],df,100,2)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def activate_at(self,name,pi=None):
        best=self.root/name
        a=activate(self.ctx,self.c,'Validation winner',True,best,self.models,self.comps,importance_result=pi)
        return best,best/'selections'/a['selection_id']
    def test_no_active(self):self.assertIsNone(load_conclusion(self.root/'empty',self.models))
    def test_real_saved_result_read_only(self):
        best,d=self.activate_at('complete',self.pi);before={p:p.read_bytes() for p in best.rglob('*') if p.is_file()}
        with patch('joblib.load',side_effect=AssertionError('Must not unpickle')):
            r=load_conclusion(best,self.models)
        self.assertEqual(r['metrics'],self.c['run']['metrics']['Testing']);self.assertEqual(r['criterion'],self.ctx['recommendation']['criterion']);self.assertEqual(r['auc'],roc_points(self.c['run'],'test')[1])
        expected=self.pi[0][self.pi[0][MEAN]>0].sort_values([MEAN,FEATURE],ascending=[False,True]).head(5).reset_index(drop=True)
        pd.testing.assert_frame_equal(r['top'],expected,check_exact=False)
        self.assertTrue(set(x['feature'] for x in r['advice'])<=set(expected[FEATURE]));self.assertLessEqual(len(r['advice']),3)
        self.assertEqual(before,{p:p.read_bytes() for p in best.rglob('*') if p.is_file()})
    def test_missing_or_invalid_importance(self):
        best,d=self.activate_at('missing');r=load_conclusion(best,self.models);self.assertEqual(r['importance_status'],'missing');self.assertTrue(r['top'].empty);self.assertFalse(r['advice'])
        best,d=self.activate_at('invalid',self.pi);f=self.pi[0].copy();f.loc[0,FEATURE]='unknown';f.to_csv(d/'feature_importance.csv',index=False)
        r=load_conclusion(best,self.models);self.assertEqual(r['importance_status'],'invalid');self.assertTrue(r['top'].empty)
    def test_top_five_and_no_positive(self):
        best,d=self.activate_at('top',self.pi);f=self.pi[0].copy();f[MEAN]=np.arange(1,len(f)+1)/100;f.to_csv(d/'feature_importance.csv',index=False)
        r=load_conclusion(best,self.models);self.assertEqual(len(r['top']),5);self.assertTrue(r['top'][MEAN].is_monotonic_decreasing)
        f[MEAN]=0;f.to_csv(d/'feature_importance.csv',index=False);r=load_conclusion(best,self.models);self.assertEqual(r['importance_status'],'no_positive');self.assertTrue(r['top'].empty)
    def test_configuration_uses_actual_saved_counts(self):
        best,_=self.activate_at('config',self.pi);r=load_conclusion(best,self.models,self.root/'empty_predictions');c=r['configuration'];m=self.c['run']['metadata'];e=self.c['run']['metrics']
        self.assertEqual(c['source_label'],'Raw 36');self.assertEqual(c['source_name'],DATA_FILE.name)
        self.assertEqual(c['scope'],'Top 6 · Pearson');self.assertEqual(c['training_n'],e['Training']['n']);self.assertEqual(c['validation_n'],e['Validation']['n']);self.assertEqual(c['testing_n'],e['Testing']['n']);self.assertEqual(c['total_n'],1500)
        self.assertEqual(c['encoding'],'One-Hot Encoding');self.assertEqual(c['scaling'],'StandardScaler' if m['algorithm']=='Logistic Regression' else 'Không');self.assertIsNone(r['testing_replay'])
    def test_variant_configuration_from_real_training(self):
        df=self.df.drop(columns=['reservation_status','reservation_status_date']).sample(1000,random_state=8)
        for kind,scaling in [('encoded','Không'),('scaled','StandardScaler'),('encoded_scaled','StandardScaler')]:
            source={'kind':kind,'name':kind+'.csv','common_hash':frame_hash(df)}
            run=train_experiment(df,['hotel','lead_time','adults'],'Decision Tree',{'max_depth':4},source=source)
            run['metadata']['feature_selection']={'mode':'all'}
            c=_configuration(run['metadata'],run['metrics']);self.assertTrue(c['refit_recipe']);self.assertEqual(c['encoding'],'One-Hot Encoding');self.assertEqual(c['scaling'],scaling);self.assertEqual(c['scope'],'Toàn bộ (3)');self.assertEqual(c['total_n'],1000)
    def test_saved_testing_replay_matches_and_rejects_changed_evidence(self):
        best,_=self.activate_at('replay',self.pi);base=self.root/'replays'
        r=open_model(self.rid,self.models);_,x,p,a,o=verify_saved_partition(r,self.df,'Testing');p['Nhãn thực tế']=o['is_canceled'];p['Đúng']=p['Nhãn thực tế']==p['Nhãn dự đoán']
        pid=save_prediction(r,x,p,'Testing',a,root=base)
        with patch('joblib.load',side_effect=AssertionError('Must not unpickle')),patch('core.prediction.engine.predict',side_effect=AssertionError('Must not predict')):
            result=load_conclusion(best,self.models,base)
        self.assertEqual(result['testing_replay']['prediction_id'],pid);self.assertEqual(result['testing_replay']['n'],a['n'])
        path=base/pid/'metadata.json';import json
        meta=json.loads(path.read_text());write_json(path,{**meta,'mode':'Training'});self.assertIsNone(load_conclusion(best,self.models,base)['testing_replay'])
        write_json(path,{**meta,'pipeline_sha256':'wrong'});self.assertIsNone(load_conclusion(best,self.models,base)['testing_replay'])
        write_json(path,meta);p.loc[0,'Nhãn dự đoán']=1-p.loc[0,'Nhãn dự đoán'];p.to_csv(base/pid/'predictions.csv',index=False,encoding='utf-8-sig');self.assertIsNone(load_conclusion(best,self.models,base)['testing_replay'])
    def test_tampered_evaluation_rejected(self):
        best,d=self.activate_at('tampered',self.pi);p=d/'evaluation.json';p.write_text('{}')
        with self.assertRaises(ValueError):load_conclusion(best,self.models)

if __name__=='__main__':unittest.main()
