import tempfile, unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from config.settings import DATA_FILE
from core.training.engine import train_experiment
from core.prediction.explanation import explanation
from core.prediction.engine import csv_input,validate,predict,transformed,evaluation,overlap
from services.model_storage import save_run
from services.prediction_service import open_model,save_prediction,history,read_prediction,trash_prediction
from services.comparison_service import build_comparison,save_comparison
from services.best_model_service import verified_comparison,verify_candidate,activate

class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name);cls.models=cls.root/'saved_models';cls.best=cls.root/'best_models';cls.comps=cls.root/'saved_comparisons';cls.hist=cls.root/'saved_predictions'
        cls.df=pd.read_csv(DATA_FILE,low_memory=False);cls.features=['hotel','lead_time','adults','children','babies','reserved_room_type','arrival_date_year','arrival_date_month','arrival_date_day_of_month'];cls.runs=[]
        for alg,params in [('Logistic Regression',{'max_iter':1000}),('KNN',{'n_neighbors':5}),('Decision Tree',{'max_depth':6}),('Random Forest',{'n_estimators':9,'max_depth':6}),('SVM',{'variant':'LinearSVC','max_iter':5000}),('SVM',{'variant':'SVC','kernel':'rbf','probability':True})]:
            rid=save_run(train_experiment(cls.df,cls.features,alg,params,sample_limit=1500),alg,root=cls.models);cls.runs.append(open_model(rid,cls.models))
        ids=[r['metadata']['run_id'] for r in cls.runs];cid=save_comparison(build_comparison(ids,cls.models),'Compare',root=cls.comps);ctx=verified_comparison(cid,cls.models,cls.comps);r=verify_candidate(ctx,ctx['recommendation']['recommended_run_ids'][0],cls.models);cls.pointer=activate(ctx,r,'Validation winner',True,cls.best,cls.models,cls.comps)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def frame(self,r):return self.df.loc[r['ids']['test'][:10],self.features+['is_canceled']].reset_index(drop=True)
    def test_all_models(self):
        for r in self.runs:
            with self.subTest(algorithm=r['metadata']['algorithm']):
                pipe=r['pipeline'];f=self.frame(r);x,issues,valid=validate(f,r['schema'],pipe,True);self.assertTrue(valid.any());x=x.loc[valid];p=predict(pipe,x);np.testing.assert_array_equal(p['Nhãn dự đoán'],pipe.predict(f.loc[valid,self.features]));self.assertEqual('P(hủy)' in p,hasattr(pipe,'predict_proba'));self.assertEqual('Decision Score' in p,hasattr(pipe,'decision_function'));self.assertEqual(transformed(pipe,x.iloc[:1]).shape[1],pipe.named_steps['model'].n_features_in_);self.assertEqual(evaluation(f,p)['n'],len(x))
                e=explanation(r,x.iloc[:1]);self.assertEqual(e['prediction'],p.iloc[0]['Nhãn dự đoán'])
                if 'P(hủy)' in p:np.testing.assert_allclose(p['P(hủy)']+p['P(không hủy)'],1)
                if r['metadata']['algorithm']=='Random Forest':self.assertEqual(len(pipe.named_steps['model'].estimators_),9)
    def test_full_pipeline_no_refit(self):
        for r in self.runs:
            pipe=r['pipeline'];x,_,mask=validate(self.frame(r),r['schema'],pipe);x=x.loc[mask].iloc[:1]
            m=pipe.named_steps['model'];z=pipe.named_steps['preprocess'].transform(x)
            with patch.object(pipe,'fit',side_effect=AssertionError('Inference must not fit')), patch.object(m,'fit',side_effect=AssertionError('Inference must not fit')):
                p=predict(pipe,x);self.assertEqual(len(p),1);self.assertEqual(p.iloc[0]['Nhãn dự đoán'],m.predict(z)[0])
                if r['metadata']['algorithm']=='Random Forest':
                    self.assertEqual(len(m.estimators_),9);self.assertAlmostEqual(float(p.iloc[0]['P(hủy)']),float(np.mean([t.predict_proba(z)[0,1] for t in m.estimators_])))
                if r['metadata']['algorithm']=='KNN':self.assertEqual(m.n_samples_fit_,len(r['ids']['train']))
    def test_all_missing_and_csv_row_ids(self):
        r=self.runs[0];f=self.frame(r).iloc[:3].copy();f.loc[0,self.features]=None
        x,i,mask=validate(f,r['schema'],r['pipeline'],True);self.assertFalse(mask[0]);self.assertTrue(mask[1:].any());p=predict(r['pipeline'],x.loc[mask]);self.assertEqual(p['STT'].tolist(),(np.flatnonzero(mask)+1).tolist())
    def test_active_and_single(self):
        r=open_model(None,self.models,self.best);self.assertEqual(r['active'],self.pointer);x,_,mask=validate(self.frame(r),r['schema'],r['pipeline']);self.assertEqual(len(predict(r['pipeline'],x.loc[mask].iloc[:1])),1)
    def test_invalid_and_unknown(self):
        r=self.runs[0];f=self.frame(r);f.loc[0,'lead_time']=-1;f['adults']=f['adults'].astype(float);f.loc[1,'adults']=1.5;f.loc[2,'reserved_room_type']='unseen';f.loc[3,'arrival_date_month']='February';f.loc[3,'arrival_date_day_of_month']=30;f.loc[4,'is_canceled']=9
        x,i,valid=validate(f,r['schema'],r['pipeline'],True);self.assertFalse(valid[[0,1,3,4]].any());self.assertTrue(((i['STT']==3)&(i['Mức']=='Cảnh báo')).any());self.assertEqual(x.columns.tolist(),self.features)
        with self.assertRaises(ValueError):validate(f.drop(columns='hotel'),r['schema'],r['pipeline'])
    def test_csv_and_history(self):
        r=self.runs[0];f=self.frame(r);f['email']='private@example.test';x,_,valid=validate(csv_input(f.to_csv(index=False).encode()),r['schema'],r['pipeline'],True);x=x.loc[valid];p=predict(r['pipeline'],x);pid=save_prediction(r,x,p,'CSV',evaluation(f,p),root=self.hist,explanation_result=explanation(r,x.iloc[:1]));files=read_prediction(pid,self.hist);self.assertIn('evaluation.json',files);self.assertIn('explanation.json',files);self.assertNotIn(b'private@example.test',files['input_data.csv']);self.assertEqual(history(self.hist)[0]['n'],len(x));trash_prediction(pid,self.hist);self.assertFalse(history(self.hist))
        with self.assertRaises(ValueError):csv_input(b'a,a\n1,2')
        with self.assertRaises(ValueError):csv_input(b'a,b\n1,2,3')
    def test_overlap(self):
        r=self.runs[0];x,_,mask=validate(self.frame(r),r['schema'],r['pipeline']);x=x.loc[mask];result=overlap(r,r['pipeline'],x,self.df);self.assertEqual(result['test_matches'],len(x));self.assertEqual(overlap(r,r['pipeline'],x,None)['status'],'unverified')
