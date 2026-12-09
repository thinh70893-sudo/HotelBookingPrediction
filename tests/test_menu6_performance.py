import copy,tempfile,unittest
from pathlib import Path
import pandas as pd
import numpy as np
from config.settings import DATA_FILE
from core.training.engine import train_experiment
from core.comparison.compatibility import compatibility
from services.model_storage import save_run
from services.comparison_service import build_comparison,save_comparison
from services.best_model_service import verified_comparison,verify_candidate

class Menu6PerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);df=pd.read_csv(DATA_FILE,low_memory=False)
        f=['hotel','lead_time','adults','children','previous_cancellations']
        a=train_experiment(df,f,'Logistic Regression',{'max_iter':500},sample_limit=1200)
        b=train_experiment(df,f[:3],'Decision Tree',{'max_depth':5},sample_limit=1200,shared_ids=a['ids'])
        ids={k:v.copy() for k,v in a['ids'].items()};ids['fit']=ids['fit'][::2];ids['train']=np.concatenate([ids['fit'],ids['validation']])
        c=train_experiment(df,f[:3],'Decision Tree',{'max_depth':4},sample_limit=1200,shared_ids=ids)
        d=train_experiment(df,f[:3],'Decision Tree',{'max_depth':3},sample_limit=1200,seed=43)
        e=train_experiment(df,f[:3]+['booking_changes'],'Decision Tree',{'max_depth':5},sample_limit=1200,shared_ids=a['ids'])
        cls.ids=[save_run(r,'M'+str(i),root=cls.root/'models') for i,r in enumerate((a,b,c,d,e))]
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def build(self,indices,mode='performance'):return build_comparison([self.ids[i] for i in indices],self.root/'models',mode=mode)
    def test_different_algorithm_features_and_training_size(self):
        r=self.build([0,1,2]);self.assertEqual(r['status'],'comparable');self.assertEqual(len(r['pairwise']),3)
        self.assertNotEqual(len(r['runs'][0]['ids']['fit']),len(r['runs'][2]['ids']['fit']))
        self.assertEqual(self.build([1,2])['status'],'comparable')
        self.assertEqual(self.build([0,1],'controlled_algorithm')['status'],'reference')
    def test_different_evaluation_and_risky_feature_block(self):
        for inds in ([0,3],[0,4]):
            r=self.build(inds);self.assertEqual(r['status'],'reference');self.assertNotIn('paired',r)
        self.assertFalse(self.build([0,1],'features')['research']['valid'])
    def test_persist_and_verify_candidate(self):
        r=self.build([0,1,2]);cid=save_comparison(r,'Mixed configurations',root=self.root/'comparisons');ctx=verified_comparison(cid,self.root/'models',self.root/'comparisons');self.assertEqual(ctx['metadata']['mode'],'performance');self.assertEqual(ctx['recommendation']['partition'],'Validation');winner=ctx['recommendation']['recommended_run_ids'][0];self.assertTrue(verify_candidate(ctx,winner,self.root/'models')['verification']['sample_predictions_match'])
    def test_source_and_group_checks(self):
        r=self.build([0,1]);runs=copy.deepcopy(r['runs']);runs[1]['metadata']['dataset_hash']='a'*64;self.assertEqual(compatibility(runs)[0],'reference');runs=copy.deepcopy(r['runs']);runs[1]['metadata']['split']['group_overlap_fit_validation']=2;self.assertEqual(compatibility(runs)[0],'reference')
