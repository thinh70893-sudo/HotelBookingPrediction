import json,tempfile,unittest
from pathlib import Path
import pandas as pd
import numpy as np
from config.settings import DATA_FILE
from core.training.engine import train_experiment,evaluate
from core.selection.analysis import exact_frame,importance,business
from services.model_storage import save_run
from services.comparison_service import build_comparison,save_comparison
from services.best_model_service import verified_comparison,verify_candidate,activate,load_active,selection_history,selection_reason
from services.history_service import trash_run

class BestModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();root=Path(cls.temp.name);cls.models=root/'saved_models';cls.comps=root/'saved_comparisons';cls.best=root/'best_models'
        cls.df=pd.read_csv(DATA_FILE,low_memory=False);features=['hotel','lead_time','adults','children','previous_cancellations','reserved_room_type'];cls.ids=[]
        for alg,params in [('Logistic Regression',{'max_iter':1000}),('Random Forest',{'n_estimators':12,'max_depth':6}),('KNN',{'n_neighbors':7}),('Decision Tree',{'max_depth':6}),('SVM',{'variant':'LinearSVC','max_iter':5000})]:
            cls.ids.append(save_run(train_experiment(cls.df,features,alg,params,sample_limit=1500),alg,root=cls.models))
        cls.cid=save_comparison(build_comparison(cls.ids,cls.models),'Five models',root=cls.comps)
        cls.ctx=verified_comparison(cls.cid,cls.models,cls.comps);cls.rid=cls.ctx['recommendation']['recommended_run_ids'][0];cls.c=verify_candidate(cls.ctx,cls.rid,cls.models)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_schema_and_selection(self):
        self.assertEqual(self.c['verification']['sample_count'],10);self.assertEqual([r['column'] for r in self.c['schema']['features']],self.c['run']['metadata']['features']);self.assertEqual(self.ctx['recommendation']['partition'],'Validation')
        other=next(i for i in self.ids if i not in self.ctx['recommendation']['recommended_run_ids'])
        with self.assertRaises(ValueError):verify_candidate(self.ctx,other,self.models)
    def test_baseline_train_only(self):
        p=self.c['run']['predictions'];b=self.c['baseline'];train=p[p.partition=='train'].set_index('row_id').y_true
        for part,name in [('train','Training'),('test','Testing'),('validation','Validation')]:
            fit=train.loc[self.c['run']['ids']['fit']+1] if part=='validation' else train;truth=p[p.partition==part].y_true;label=fit.value_counts().sort_index().idxmax();expected=evaluate(truth,np.full(len(truth),label));self.assertEqual(b[name]['Confusion Matrix'],expected['Confusion Matrix']);self.assertEqual(b[name]['fit_n'],len(fit))
    def test_exact_data_and_importance(self):
        r=self.c['run'];self.assertIsNotNone(exact_frame(r,[self.df]));bad=self.df.copy();bad.loc[0,'lead_time']+=1;self.assertIsNone(exact_frame(r,[bad]));f,info=importance(r,r['pipeline'],self.df,100,2);self.assertEqual(set(f['Thuộc tính']),set(r['metadata']['features']));self.assertEqual(info['sample_n'],100);self.assertTrue(np.isfinite(f['Mức giảm F1 trung bình']).all())
    def test_business(self):
        b=business(self.c['run'],20000,200000);self.assertEqual(b['estimated_cost'],b['FP']*20000+b['FN']*200000)
        with self.assertRaises(ValueError):business(self.c['run'],-1,0)
    def test_tampered_recommendation(self):
        p=self.comps/self.cid/'recommendation.json';old=p.read_bytes();v=json.loads(old);v['partition']='Testing';p.write_text(json.dumps(v))
        try:
            with self.assertRaises(ValueError):verified_comparison(self.cid,self.models,self.comps)
        finally:p.write_bytes(old)
    def test_activate_load_protect_and_hash(self):
        with self.assertRaises(ValueError):activate(self.ctx,self.c,'',False,self.best,self.models,self.comps)
        a=activate(self.ctx,self.c,'Validation winner',True,self.best,self.models,self.comps);pointer,pipe,schema=load_active(self.best,self.models);self.assertEqual(pointer,a);x=self.c['run']['test_examples'];self.assertTrue(np.array_equal(pipe.predict(x),self.c['run']['pipeline'].predict(x)))
        with self.assertRaises(ValueError):trash_run(self.rid,self.models)
        p=self.models/self.rid/'pipeline.joblib';old=p.read_bytes();p.write_bytes(old+b'x')
        try:
            with self.assertRaises(ValueError):load_active(self.best,self.models)
            with self.assertRaises(ValueError):activate(self.ctx,self.c,'changed',True,self.best,self.models,self.comps)
        finally:p.write_bytes(old)
        a2=activate(self.ctx,self.c,'Reconfirmed',True,self.best,self.models,self.comps);self.assertNotEqual(a2['selection_id'],a['selection_id']);self.assertEqual(len(selection_history(self.best)),2)
    def test_auto_reason_without_manual_note(self):
        with tempfile.TemporaryDirectory() as root:
            a=activate(self.ctx,self.c,'',True,root,self.models,self.comps)
            m=selection_history(root)[0];reason=selection_reason(self.ctx,self.c['run']['metadata'])
            self.assertEqual(m['reason'],reason);self.assertEqual(m['automatic_reason'],reason);self.assertEqual(m['user_note'],'')
            metric=self.ctx['recommendation']['criterion'];value=self.c['run']['metrics']['Validation'][metric]
            self.assertIn(f'{metric} Validation = {value:.2%}',reason)
            self.assertEqual(load_active(root,self.models)[0],a)
            activate(self.ctx,self.c,'  Ghi chú thử nghiệm  ',True,root,self.models,self.comps)
            notes=selection_history(root);self.assertTrue(any(x['user_note']=='Ghi chú thử nghiệm' and x['reason'].startswith(reason) for x in notes))
    def test_auto_reason_tied_validation(self):
        from core.comparison.ranking import rank_models
        metrics=self.ctx['result']['metrics'].copy();metrics.loc[metrics['Tập']=='Validation','F1-score']=.5
        rank,rec=rank_models(metrics,'comparable','F1-score');ctx={**self.ctx,'ranking':rank,'recommendation':rec}
        reason=selection_reason(ctx,self.c['run']['metadata'])
        self.assertIn('đồng hạng',reason);self.assertIn('50.00%',reason);self.assertNotIn('Cao hơn ứng viên',reason)
        with self.assertRaises(ValueError):selection_reason({**ctx,'recommendation':{**rec,'partition':'Testing'}},self.c['run']['metadata'])
    def test_old_run_without_examples(self):
        p=self.models/self.rid/'test_examples.json';old=p.read_bytes();p.unlink()
        try:
            with self.assertRaises(ValueError):verify_candidate(self.ctx,self.rid,self.models)
            r=self.c['run'];ex=self.df.loc[r['ids']['test'][:10],r['metadata']['features']];self.assertTrue(verify_candidate(self.ctx,self.rid,self.models,ex)['verification']['sample_predictions_match'])
        finally:p.write_bytes(old)
