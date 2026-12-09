import unittest,tempfile,copy,json
from pathlib import Path
import pandas as pd
import numpy as np
from config.settings import DATA_FILE
from services.dataset_service import save_pair,load_pair,FILES,digest
from core.preprocessing.engine import replay
from core.training.engine import train_experiment
from core.training.split_manager import shared_split,PARTS
from core.data.data_dictionary import LEAK
from services.model_storage import save_run
from services.comparison_service import build_comparison,save_comparison
from services.prediction_service import open_model
from services.best_model_service import verified_comparison,verify_candidate,activate,load_active
from services.history_service import catalog
from core.comparison.research import compare_pair
from core.training.experiment_policy import eligible_for_prediction

class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.base=Path(cls.tmp.name);cls.raw=pd.read_csv(DATA_FILE,low_memory=False)
        acts=[{'kind':'fill','column':'agent','value':'No_Agent'},{'kind':'fill','column':'company','value':'No_Company'},{'kind':'fill','column':'country','value':'Unknown'},{'kind':'drop_rows','indices':cls.raw.index[cls.raw.adr<0].tolist()}]
        cls.config={'missing':{'children':{'method':'Mode'}},'outliers':{},'features':None};cls.original_digest=digest(DATA_FILE);cls.clean=replay(cls.raw,acts)
        cls.folder=save_pair(cls.raw,cls.clean,cls.config,acts,[{'Bước':'Outlier','Thao tác':'ADR âm','Dòng trước':len(cls.raw),'Dòng sau':len(cls.clean)}],DATA_FILE.name,cls.original_digest,True,cls.base/'processed')
        cls.a,cls.b,cls.meta,cls.cfg=load_pair(cls.folder);cls.sid,cls.parts=shared_split(cls.raw,cls.b,cls.meta,sample_limit=1500,root=cls.base/'splits');cls.features=['hotel','lead_time','adults','children','previous_cancellations'];cls.models=cls.base/'models';cls.ids={}
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def train(self,mode,alg='Decision Tree',params=None):
        kind={'leakage_a':'clean36','leakage_b':'clean34','cleaning_raw':'raw','cleaning_clean':'clean34','official':'clean34'}[mode];df={'raw':self.raw,'clean36':self.a,'clean34':self.b}[kind];prefix='raw' if kind=='raw' else 'clean';features=self.features+(['reservation_status','reservation_status_date'] if mode=='leakage_a' else []);source={'kind':kind,'version_id':self.meta['version_id'],'source_sha256':self.meta['source_sha256'],'raw_hash':self.meta['raw_hash'],'common_hash':self.meta['common_hash'],'pair_hashes':self.meta['hashes']};r=train_experiment(df,features,alg,params or {},{} if kind=='raw' else self.cfg['config'],[] if kind=='raw' else self.cfg['cleaning_actions'],source,sample_limit=1500,experiment_mode=mode,shared_ids={k:self.parts[prefix+'_'+k] for k in PARTS},shared_split_id=self.sid);return save_run(r,mode,root=self.models)
    def test_full_csv_and_lineage(self):
        self.assertEqual(self.a.shape,(119389,36));self.assertEqual(self.b.shape,(119389,34));pd.testing.assert_frame_equal(self.a.drop(columns=sorted(LEAK)),self.b);self.assertEqual(digest(DATA_FILE),self.original_digest);self.assertEqual(len(pd.read_csv(self.folder/'removed_rows.csv')),1);self.assertEqual(self.a.children.isna().sum(),4)
    def test_split_reuse(self):
        sid,z=shared_split(self.raw,self.b,self.meta,sample_limit=1500,root=self.base/'splits');self.assertEqual(sid,self.sid)
        for k in z:np.testing.assert_array_equal(z[k],self.parts[k])
        for k in ('test','validation'):np.testing.assert_array_equal(z['raw_'+k],z['clean_'+k])
    def test_all_five_leakage_pairs(self):
        for alg,params in [('Logistic Regression',{'max_iter':500}),('KNN',{'n_neighbors':7}),('Decision Tree',{'max_depth':8}),('Random Forest',{'n_estimators':10,'max_depth':8}),('SVM',{'variant':'LinearSVC','max_iter':5000})]:
            a,b=[self.train(m,alg,params) for m in ('leakage_a','leakage_b')];r=build_comparison([a,b],self.models);self.assertEqual(r['status'],'reference');self.assertTrue(r['research']['valid'],r['research']['errors']);self.assertEqual(len(r['research']['delta']),8)
            with self.assertRaises(ValueError):open_model(a,self.models)
            self.assertTrue(eligible_for_prediction(open_model(b,self.models)['metadata']))
    def test_cleaning_pair_and_save(self):
        a,b=[self.train(m) for m in ('cleaning_raw','cleaning_clean')];r=build_comparison([a,b],self.models);self.assertTrue(r['research']['valid'],r['research']['errors']);cid=save_comparison(r,'A/B',root=self.base/'comps');p=self.base/'comps'/cid;self.assertTrue((p/'research_delta.csv').is_file());self.assertEqual(json.loads((p/'recommendation.json').read_text())['recommended_run_ids'],[])
        bad=copy.deepcopy(r['runs']);bad[0]['metadata']['parameters']['max_depth']=999;self.assertFalse(compare_pair(bad)['valid'])
    def test_active_v2_and_reuse_clean34(self):
        a=self.train('leakage_a');b=self.train('official');c=self.train('cleaning_raw');
        self.assertTrue(build_comparison([a,b],self.models)['research']['valid']);self.assertTrue(build_comparison([c,b],self.models)['research']['valid'])
        d=self.train('official','Random Forest',{'n_estimators':10,'max_depth':6});result=build_comparison([b,d],self.models);self.assertEqual(result['status'],'comparable')
        out=self.base/'comps';cid=save_comparison(result,'Best V2',root=out);ctx=verified_comparison(cid,self.models,out);rid=ctx['recommendation']['recommended_run_ids'][0];candidate=verify_candidate(ctx,rid,self.models);active=activate(ctx,candidate,'Kiểm thử V2',True,self.base/'best',self.models,out);pointer,pipe,schema=load_active(self.base/'best',self.models);self.assertEqual(pointer['run_id'],active['run_id']);self.assertEqual(len(pipe.predict(self.b.loc[self.parts['clean_test'][:1],self.features])),1)
    def test_performance_raw_clean_different_algorithms(self):
        a=self.train('cleaning_raw');b=self.train('official','Random Forest',{'n_estimators':10,'max_depth':5})
        r=build_comparison([a,b],self.models,mode='performance');self.assertEqual(r['status'],'comparable');self.assertIn('paired',r);self.assertNotIn('research',r)
        bad=copy.deepcopy(r['runs']);bad[1]['metadata']['source']['source_sha256']='unrelated';from core.comparison.compatibility import compatibility
        self.assertEqual(compatibility(bad)[0],'reference')
        self.assertEqual(build_comparison([a,b],self.models,mode='cleaning')['status'],'reference')
        leak=self.train('leakage_a');self.assertEqual(build_comparison([leak,b],self.models,mode='performance')['status'],'reference')
    def test_review_required(self):
        with self.assertRaises(ValueError):save_pair(self.raw,self.clean,{},[],[],'a','b',False,self.base/'processed')
    def test_policy(self):
        for c in ['name','is_canceled','reservation_status','booking_changes']:
            self.assertFalse(eligible_for_prediction({'features':[c]}))
        with self.assertRaises(ValueError):train_experiment(self.a,['reservation_status'],'Decision Tree',{})
if __name__=='__main__':unittest.main()
