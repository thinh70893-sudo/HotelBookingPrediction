import copy,tempfile,unittest
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from config.settings import DATA_FILE
from core.training.engine import train_experiment
from core.comparison.diagnostics import roc_points,latency,learning_curve_saved
from core.comparison.compatibility import compatibility
from services.model_storage import save_run
from services.history_service import read_run,load_pipeline
from services.comparison_service import build_comparison,save_comparison

class V4DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.base=Path(cls.tmp.name);cls.df=pd.read_csv(DATA_FILE,low_memory=False)
        cls.features=['hotel','lead_time','adults','children','previous_cancellations'];cls.ids=[]
        for alg,params in [('Decision Tree',{'max_depth':5}),('SVM',{'variant':'LinearSVC','max_iter':3000})]:
            r=train_experiment(cls.df,cls.features,alg,params,sample_limit=800)
            cls.ids.append(save_run(r,alg,root=cls.base/'models'))
        cls.result=build_comparison(cls.ids,cls.base/'models')
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_scores_and_legacy(self):
        for r in self.result['runs']:
            for part in ('validation','train','test'):
                p=r['predictions'].query('partition==@part');points,auc=roc_points(r,part)
                self.assertAlmostEqual(auc,roc_auc_score(p.y_true,p.y_score));self.assertEqual(tuple(points.iloc[-1]),(1.,1.))
            old={**r,'predictions':r['predictions'].drop(columns='y_score')};self.assertIsNone(roc_points(old,'test'))
    def test_fair_setup(self):
        self.assertEqual(self.result['status'],'comparable')
        runs=copy.deepcopy(self.result['runs']);runs[1]['metadata']['preprocessing'][0]['missing']='Constant';self.assertEqual(compatibility(runs)[0],'comparable');self.assertEqual(compatibility(runs,controlled=True)[0],'reference')
        runs=copy.deepcopy(self.result['runs']);runs[1]['metadata']['features'].pop();self.assertEqual(compatibility(runs)[0],'comparable');self.assertEqual(compatibility(runs,controlled=True)[0],'reference')
    def test_latency_learning_and_saved_report(self):
        rid=self.ids[0];run=read_run(rid,self.base/'models');pipe=load_pipeline(rid,self.base/'models');before=pipe.predict(run['test_examples'])
        med,p95=latency(pipe,run['test_examples'],5);self.assertGreater(med,0);self.assertGreaterEqual(p95,med)
        curve=learning_curve_saved(run,pipe,self.df);self.assertEqual(len(curve),4);self.assertEqual(curve.iloc[-1]['Số mẫu Fit'],len(run['ids']['fit']));self.assertTrue(curve[['Fit F1','Validation F1']].apply(lambda x:x.between(0,1).all()).all());np.testing.assert_array_equal(before,pipe.predict(run['test_examples']))
        cid=save_comparison(self.result,'V4 test',root=self.base/'reports',diagnostics={'latency':pd.DataFrame([{'Mã':rid,'Median (ms)':med,'P95 (ms)':p95}]),'learning':curve.assign(Mã=rid)})
        p=self.base/'reports'/cid;self.assertEqual(len(pd.read_csv(p/'roc_auc.csv')),6);self.assertTrue((p/'latency.csv').is_file());self.assertTrue((p/'learning_curve.csv').is_file())
