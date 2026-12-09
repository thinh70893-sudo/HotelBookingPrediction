import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score
from core.training.engine import train_experiment,partition,evaluate,BLOCKED
from core.training.pipeline import build_pipeline
from core.data.data_dictionary import FIELDS,REVIEW
from services.model_storage import save_run,list_runs

class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=pd.read_csv(Path(__file__).resolve().parents[1]/'data'/'hotel_booking.csv');cls.features=[c for c in FIELDS if c not in BLOCKED|REVIEW]
    def test_metrics(self):
        y=[0,0,0,1,1,1,1];p=[0,0,1,0,1,1,1];r=evaluate(y,p)
        self.assertEqual(r['Confusion Matrix'],[[2,1],[1,3]]);self.assertAlmostEqual(r['Accuracy'],5/7);self.assertAlmostEqual(r['Precision'],.75);self.assertAlmostEqual(r['Recall'],.75);self.assertAlmostEqual(r['F1-score'],.75)
        self.assertEqual(evaluate([0,1],[0,0])['F1-score'],0)
    def test_group_split(self):
        a=partition(self.df,sample_limit=3000);b=partition(self.df,sample_limit=3000)
        self.assertEqual(a['group_overlap'],0);self.assertFalse(set(a['train'])&set(a['test']));self.assertFalse(set(a['fit'])&set(a['validation']));self.assertEqual(set(a['train']),set(a['fit'])|set(a['validation']));np.testing.assert_array_equal(a['test'],b['test'])
        for grouped in [True,False]:
            z=partition(self.df,sample_limit=3000,grouped=grouped);self.assertEqual(len(z['train'])+len(z['test']),3000)
    def test_blocks(self):
        for c in ['is_canceled','reservation_status','name']:
            with self.assertRaises(ValueError):train_experiment(self.df,[c],'Decision Tree',{})
    def test_train_only_fit(self):
        f=pd.DataFrame({'lead_time':[1,2,3,99999],'hotel':['A','B','A','UNSEEN'],'agent':[1.,2.,None,1.]});y=[0,1,0,1]
        cfg={'missing':{'lead_time':{'method':'Mean'}},'encoding':{'hotel':{'method':'Binary Mapping'},'agent':{'method':'Frequency'}},'scaling':{'lead_time':{'method':'Standard'}},'outliers':{'lead_time':{'method':'Capping','detection':'IQR','factor':1.5}}}
        p,_=build_pipeline(list(f),'Decision Tree',{},cfg);p.fit(f.iloc[:3],y[:3]);t=p.named_steps['preprocess'];a=t.named_transformers_['f0'];self.assertEqual(a.named_steps['impute'].statistics_[0],2);self.assertEqual(a.named_steps['scale'].mean_[0],2);self.assertEqual(a.named_steps['outlier'].bounds_[:2],(0.,4.));self.assertNotIn('UNSEEN',t.named_transformers_['f1'].named_steps['encode'].mapping_);self.assertEqual(t.transform(f.iloc[[3]]).shape[0],1)
    def test_numeric_category_consistent(self):
        p,_=build_pipeline(['agent'],'Decision Tree',{});p.fit(pd.DataFrame({'agent':[1.,2.,None]}),[0,1,0]);t=p.named_steps['preprocess'];a=t.transform(pd.DataFrame({'agent':[1]}));b=t.transform(pd.DataFrame({'agent':[1.]}));np.testing.assert_array_equal(a.toarray() if hasattr(a,'toarray') else a,b.toarray() if hasattr(b,'toarray') else b)
    def test_all_algorithms_save_reload(self):
        configs=[('Logistic Regression',{'C':1,'max_iter':1000}),('KNN',{'n_neighbors':15,'metric':'minkowski','p':2,'algorithm':'brute'}),('Decision Tree',{'max_depth':10}),('Random Forest',{'n_estimators':20,'max_depth':10}),('SVM',{'variant':'LinearSVC','max_iter':5000}),('SVM',{'variant':'SVC','kernel':'rbf','gamma':'scale'})];hashes=[]
        with tempfile.TemporaryDirectory() as folder:
            for alg,params in configs:
                with self.subTest(algorithm=alg,params=params):
                    r=train_experiment(self.df,self.features,alg,params,sample_limit=3000);hashes.append(r['metadata']['split_hashes'])
                    for name,part in [('Training','train'),('Validation','validation'),('Testing','test')]:
                        pred=r['predictions'].query('partition == @part'); y=pred.y_true;p=pred.y_pred;score=r['metrics'][name];self.assertEqual(score['Confusion Matrix'],confusion_matrix(y,p,labels=[0,1]).tolist());self.assertAlmostEqual(score['Accuracy'],accuracy_score(y,p));self.assertAlmostEqual(score['Precision'],precision_score(y,p,zero_division=0));self.assertAlmostEqual(score['Recall'],recall_score(y,p,zero_division=0));self.assertAlmostEqual(score['F1-score'],f1_score(y,p,zero_division=0))
                    run_id=save_run(r,'Kiểm thử',root=folder);loaded=joblib.load(Path(folder)/run_id/'pipeline.joblib');np.testing.assert_array_equal(loaded.predict(r['test_examples']),r['pipeline'].predict(r['test_examples']))
            self.assertEqual(len(list_runs(folder)),6);self.assertTrue(all(h==hashes[0] for h in hashes))
if __name__=='__main__':unittest.main()
