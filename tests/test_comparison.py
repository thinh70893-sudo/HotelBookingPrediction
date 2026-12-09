import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from core.training.engine import train_experiment,evaluate
from services.model_storage import save_run
from services.comparison_service import build_comparison,save_comparison,list_comparisons
from core.comparison.compatibility import compatibility
from core.comparison.ranking import rank_models
from core.comparison.prediction_comparison import paired_predictions,pairwise
from components.comparison_charts import score_chart,matrix_chart,generalization_chart,gap_chart,performance_chart,disagreement_chart

class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)/'models';cls.out=Path(cls.temp.name)/'comparisons'
        df=pd.read_csv(Path(__file__).resolve().parents[1]/'data'/'hotel_booking.csv');features=['hotel','lead_time','adults','children','previous_cancellations','reserved_room_type']
        cls.ids=[]
        for alg,p in [('Logistic Regression',{'max_iter':1000}),('KNN',{'n_neighbors':7}),('Decision Tree',{'max_depth':6}),('Random Forest',{'n_estimators':12,'max_depth':6}),('SVM',{'variant':'LinearSVC','max_iter':5000})]:
            r=train_experiment(df,features,alg,p,sample_limit=1500);cls.ids.append(save_run(r,alg,root=cls.root))
        r=train_experiment(df,features,'Decision Tree',{'max_depth':5},sample_limit=1500,seed=43);cls.other=save_run(r,'Different split',root=cls.root)
        cls.result=build_comparison(cls.ids,cls.root)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_five_algorithms_and_no_joblib(self):
        with patch('joblib.load',side_effect=AssertionError('Must not load model')):r=build_comparison(self.ids,self.root)
        self.assertEqual(r['status'],'comparable');self.assertEqual(len(r['metrics']),15);self.assertEqual(len(r['pairwise']),10)
        for _,row in r['metrics'].iterrows():
            run=next(x for x in r['runs'] if x['metadata']['run_id']==row['Mã']);part={'Training':'train','Validation':'validation','Testing':'test'}[row['Tập']];p=run['predictions'].query('partition==@part');e=evaluate(p.y_true,p.y_pred)
            for k in ['Accuracy','Precision','Recall','F1-score']:self.assertAlmostEqual(row[k],e[k])
            self.assertEqual(row[['TN','FP','FN','TP']].tolist(),np.array(e['Confusion Matrix']).ravel().tolist())
    def test_different_split_and_source_block_ranking(self):
        r=build_comparison([self.ids[0],self.other],self.root);self.assertEqual(r['status'],'reference');self.assertNotIn('paired',r)
        with self.assertRaises(ValueError):rank_models(r['metrics'],r['status'])
        x=copy.deepcopy(self.result['runs'][:2]);x[1]['metadata']['dataset_hash']='a'*64;self.assertEqual(compatibility(x)[0],'reference')
        with self.assertRaises(ValueError):paired_predictions(x,'reference')
    def test_invalid_metrics_and_labels(self):
        x=copy.deepcopy(self.result['runs'][:2]);x[1]['metrics']['Testing']['Accuracy']=-1;self.assertEqual(compatibility(x)[0],'invalid')
        x=copy.deepcopy(self.result['runs'][:2]);p=x[1]['predictions'];p.loc[p.partition=='validation','y_true']=1-p.loc[p.partition=='validation','y_true'];z=p[p.partition=='validation'];x[1]['metrics']['Validation']=evaluate(z.y_true,z.y_pred);self.assertEqual(compatibility(x)[0],'invalid')
    def test_pairwise_counts(self):
        p=self.result['paired']['test'];f,m=pairwise(p,self.ids);self.assertTrue(np.allclose(m,m.T));self.assertTrue(np.allclose(np.diag(m),0));self.assertTrue((f[['Cả hai đúng','Chỉ A đúng','Chỉ B đúng','Cả hai sai']].sum(axis=1)==len(p)).all());self.assertTrue((f['Bất đồng']==f['Chỉ A đúng']+f['Chỉ B đúng']).all())
    def test_ranking_validation_only_and_ties(self):
        f=self.result['metrics'].copy();rank,rec=rank_models(f,'comparable');f.loc[f['Tập']=='Testing','F1-score']=1-f.loc[f['Tập']=='Testing','F1-score'];self.assertEqual(rank_models(f,'comparable')[1],rec)
        f.loc[f['Tập']=='Validation','F1-score']=.5;_,rec=rank_models(f,'comparable');self.assertIsNone(rec['unique_winner']);self.assertEqual(set(rec['recommended_run_ids']),set(self.ids))
    def test_save_snapshot(self):
        rid=save_comparison(self.result,'Test',root=self.out);p=self.out/rid;self.assertTrue((p/'predictions_comparison.csv').is_file());rec=json.loads((p/'recommendation.json').read_text());self.assertEqual(rec['partition'],'Validation');self.assertEqual(len(pd.read_csv(p/'metrics_comparison.csv')),15);self.assertIn(rid,[r['comparison_id'] for r in list_comparisons(self.out)])
        r=build_comparison([self.ids[0],self.other],self.root);rid=save_comparison(r,'Reference',root=self.out);p=self.out/rid;self.assertFalse((p/'predictions_comparison.csv').exists());self.assertEqual(json.loads((p/'recommendation.json').read_text())['recommended_run_ids'],[])
    def test_figures(self):
        r=self.result;labels={x:str(i) for i,x in enumerate(self.ids)};f=r['metrics'];row=f.iloc[0];mx=int(f[['TN','FP','FN','TP']].max().max());figs=[score_chart(f,labels,'Validation'),score_chart(f,labels,'Testing','Recall'),matrix_chart(row,False,mx),matrix_chart(row,True),generalization_chart(f,labels,'F1-score'),gap_chart(r['gaps'],labels,'F1-score'),performance_chart(r['performance'],labels,'Fit cuối (s)'),disagreement_chart(r['disagreement'],labels)];self.assertTrue(all(len(fig.data)>0 for fig in figs));self.assertTrue(np.allclose(np.array(figs[3].data[0].z).sum(axis=1),1))
    def test_missing_and_duplicate_runs(self):
        with self.assertRaises(ValueError):build_comparison([self.ids[0],self.ids[0]],self.root)
        with self.assertRaises(ValueError):build_comparison(['../bad',self.ids[0]],self.root)
        with self.assertRaises(ValueError):build_comparison([self.ids[0]],self.root)
