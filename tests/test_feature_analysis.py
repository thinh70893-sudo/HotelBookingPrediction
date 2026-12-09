import copy,tempfile,unittest,json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from config.settings import DATA_FILE
from core.features.analysis import candidates,partitions,analyze,make_plan,validate_plan
from core.training.engine import train_experiment
from core.data.data_dictionary import PRIVATE,LEAK,REVIEW
from services.feature_selection_service import save_plan,load_plan,list_plans
from services.model_storage import save_run
from services.comparison_service import build_comparison,save_comparison
from core.comparison.research import compare_features
from services.dataset_service import save_pair,load_pair,digest

class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.df=pd.read_csv(DATA_FILE,low_memory=False);cls.settings={'test':20,'val':20,'seed':42,'grouped':True,'limit':1500};cls.source={'kind':'raw','experiment_mode':'standard','name':DATA_FILE.name};cls.sid,cls.ids=partitions(cls.df,cls.source,None,cls.settings);cls.features=['hotel','lead_time','adults','children','previous_cancellations'];cls.fit=cls.df.loc[cls.ids['fit']]
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_pearson_spearman_actual(self):
        f=candidates(self.df);self.assertFalse(set(f)&(PRIVATE|LEAK|{'is_canceled'}));self.assertFalse(set(candidates(self.df,'official'))&REVIEW)
        for method in ('Pearson','Spearman'):
            m,r=analyze(self.df,self.ids['fit'],f,method)
            self.assertNotIn('agent',m);self.assertNotIn('hotel',m);self.assertIn('is_repeated_guest',m)
            exp=self.fit[['lead_time','is_canceled']].corr(method=method.lower()).iloc[0,1]
            self.assertAlmostEqual(m.loc['lead_time','is_canceled'],exp)
            self.assertTrue(pd.isna(r.set_index('Thuộc tính').loc['hotel','Điểm']))
            self.assertTrue(r['Độ lớn'].dropna().is_monotonic_decreasing)
    def test_mi_and_no_validation_testing_access(self):
        m,r=analyze(self.df,self.ids['fit'],self.features,'Mutual Information')
        x=pd.factorize(self.fit.hotel,sort=False)[0].reshape(-1,1);expected=mutual_info_classif(x,self.fit.is_canceled,discrete_features=True,random_state=42)[0]
        self.assertAlmostEqual(r.set_index('Thuộc tính').loc['hotel','Điểm'],expected)
        changed=self.df.copy();other=changed.index.difference(self.ids['fit']);changed.loc[other,'lead_time']=99999;changed.loc[other,'is_canceled']=1-changed.loc[other,'is_canceled']
        m2,r2=analyze(changed,self.ids['fit'],self.features,'Mutual Information');pd.testing.assert_frame_equal(m,m2);pd.testing.assert_frame_equal(r,r2)
        with self.assertRaises(ValueError):analyze(self.df,self.ids['fit'],['reservation_status'],'Pearson')
    def test_plan_persist_and_reuse(self):
        p=make_plan(self.df,self.source,'Raw','raw',self.settings,self.sid,self.ids,'Pearson',self.features)
        rid=save_plan(p,self.root/'plans');p=load_plan(rid,self.root/'plans');self.assertEqual(list_plans(self.root/'plans')[0]['selection_id'],rid)
        sid,ids=partitions(self.df,self.source,None,self.settings);validate_plan(p,self.df,self.source,'raw',self.settings,sid,ids,self.features)
        with self.assertRaises(ValueError):validate_plan(p,self.df,self.source,'raw',{**self.settings,'seed':43},sid,ids,self.features)
        with self.assertRaises(ValueError):validate_plan(p,self.df,self.source,'raw',self.settings,sid,ids,self.features[:-1])
    def test_pair_split_and_feature_ab(self):
        raw=self.df;folder=save_pair(raw,raw,{},[],[],DATA_FILE.name,digest(DATA_FILE),True,self.root/'processed');a,b,m,cfg=load_pair(folder)
        source={'kind':'clean34','experiment_mode':'official','version_id':m['version_id']};pair=(raw,b,m)
        sid,ids=partitions(b,source,pair,self.settings,self.root/'splits');sid2,ids2=partitions(a,{**source,'kind':'clean36'},pair,self.settings,self.root/'splits');self.assertEqual(sid,sid2)
        for p in ids:np.testing.assert_array_equal(ids[p],ids2[p])
        selected=self.features[:3];plan=make_plan(b,source,'Clean34','test',self.settings,sid,ids,'Mutual Information',selected);validate_plan(plan,b,source,'test',self.settings,sid,ids,selected)
        run_ids=[]
        for f in (self.features,selected):
            r=train_experiment(b,f,'Decision Tree',{'max_depth':5},source=source,sample_limit=1500,experiment_mode='official',shared_ids=ids,shared_split_id=sid)
            if f==selected:r['metadata']['feature_selection']={'selection_id':'test','method':'Mutual Information','fit_hash':plan['split_hashes']['fit']}
            self.assertEqual(r['metadata']['split_hashes'],plan['split_hashes']);run_ids.append(save_run(r,'Feature test',root=self.root/'models'))
        self.assertEqual(build_comparison(run_ids,self.root/'models')['status'],'comparable')
        r=build_comparison(run_ids,self.root/'models',feature_selection=True);self.assertEqual(r['status'],'reference');self.assertTrue(r['research']['valid'],r['research']['errors']);self.assertEqual(r['research']['feature_counts'],[5,3]);self.assertEqual(len(r['research']['delta']),8)
        bad=copy.deepcopy(r['runs']);bad[1]['metadata']['parameters']['max_depth']=99;self.assertFalse(compare_features(bad)['valid'])
        cid=save_comparison(r,'Feature A/B',root=self.root/'reports');folder=self.root/'reports'/cid;self.assertTrue((folder/'research_delta.csv').is_file());self.assertEqual(json.loads((folder/'recommendation.json').read_text())['recommended_run_ids'],[])
