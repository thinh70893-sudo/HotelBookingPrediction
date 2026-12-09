"""V6 regression: independent full exports, recipe replay, safety and lineage."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config.settings import DATA_FILE
from services.dataset_service import save_pair,load_pair,digest,csv_catalog,archive_csv,verify_export
from services.transform_export_service import VARIANTS,selected_variants
from core.training.engine import train_experiment,frame_hash
from core.training.split_manager import shared_split,PARTS
from core.features.analysis import analyze,top_k_features,training_candidates
from services.model_storage import save_run
from services.prediction_service import open_model
from services.comparison_service import build_comparison
from core.selection.analysis import importance
from core.comparison.diagnostics import roc_points

class V6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        cls.raw=pd.read_csv(DATA_FILE,low_memory=False).sample(1800,random_state=42).sort_index()
        cls.sha=digest(DATA_FILE);cls.folder=save_pair(cls.raw,cls.raw,{},[],[],DATA_FILE.name,cls.sha,True,cls.root/'processed',encoding=True,scaling=True,split_root=cls.root/'splits')
        cls.a,cls.b,cls.meta,cls.cfg=load_pair(cls.folder)
        cls.info=json.loads((cls.folder/'transform_metadata.json').read_text());cls.sid,cls.parts=shared_split(cls.raw,cls.b,cls.meta,root=cls.root/'splits')
        cls.ids={k:cls.parts['clean_'+k] for k in PARTS}
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_choices(self):
        self.assertEqual(selected_variants(),[])
        self.assertEqual(selected_variants(True,False),['encoded'])
        self.assertEqual(selected_variants(False,True),['scaled'])
        self.assertEqual(selected_variants(True,True),list(VARIANTS))
    def test_all_rows_and_fit_only(self):
        self.assertEqual(len(csv_catalog(self.folder)),5)
        for k in VARIANTS:
            e,p=verify_export(self.folder,k);z=pd.read_csv(p,low_memory=False)
            self.assertEqual(z.shape,(len(self.raw),e['columns']));np.testing.assert_array_equal(z.is_canceled,self.b.is_canceled)
            self.assertNotIn('reservation_status',z);self.assertNotIn('reservation_status_date',z)
            if e['encoding']:
                self.assertNotIn('hotel',z);self.assertTrue(z.filter(regex='^hotel_').isin([0,1]).all().all())
            else:self.assertEqual(z.hotel.tolist(),self.b.hotel.tolist())
            if e['scaling']:
                scaler=StandardScaler().fit(self.b.loc[self.ids['fit'],['lead_time']]);np.testing.assert_allclose(z.lead_time,scaler.transform(self.b[['lead_time']]).ravel(),atol=1e-12)
            else:np.testing.assert_allclose(z.lead_time,self.b.lead_time)
        self.assertEqual(digest(DATA_FILE),self.sha)
    def source(self,k):
        e,_=verify_export(self.folder,k)
        return {'kind':k,'name':e['filename'],'version_id':self.meta['version_id'],'folder':self.folder.name,'source_sha256':self.meta['source_sha256'],'raw_hash':self.meta['raw_hash'],'common_hash':self.meta['common_hash'],'pair_hashes':self.meta['hashes'],'export_sha256':e['sha256'],'export_fit_hash':e['fit_hash']}
    def test_five_algorithms_each_variant(self):
        models=[];f=['hotel','lead_time','adults','children','previous_cancellations']
        for kind in VARIANTS:
            for alg,params in [('Logistic Regression',{'max_iter':500}),('KNN',{'n_neighbors':5}),('Decision Tree',{'max_depth':5}),('Random Forest',{'n_estimators':10,'max_depth':5}),('SVM',{'variant':'LinearSVC','max_iter':5000})]:
                run=train_experiment(self.b,f,alg,params,source=self.source(kind),shared_ids=self.ids,shared_split_id=self.sid,experiment_mode='official')
                self.assertEqual(run['metadata']['source']['kind'],kind)
                self.assertEqual(run['pipeline'].feature_names_in_.tolist(),f)
                self.assertEqual(run['metadata']['preprocessing'][1]['scaling'],'None' if kind=='encoded' else 'Standard')
                self.assertIsNotNone(roc_points(run,'test'))
                rid=save_run(run,kind+' '+alg,root=self.root/'models');m=open_model(rid,self.root/'models')
                np.testing.assert_array_equal(m['pipeline'].predict(self.b.loc[self.ids['test'][:5],f]),run['pipeline'].predict(self.b.loc[self.ids['test'][:5],f]))
                if alg=='Decision Tree':models.append(rid)
                if alg=='Logistic Regression':self.assertEqual(len(importance(run,run['pipeline'],self.b,30,2)[0]),len(f))
        r=build_comparison(models,self.root/'models',mode='performance');self.assertEqual(r['status'],'comparable')
    def test_new_split_refits_and_top_k(self):
        sid,z=shared_split(self.raw,self.b,self.meta,seed=55,sample_limit=600,root=self.root/'splits');ids={k:z['clean_'+k] for k in PARTS};f=training_candidates(self.b,'official')
        _,rank=analyze(self.b,ids['fit'],f,'Pearson',55);selected=top_k_features(rank,f,3)
        run=train_experiment(self.b,selected,'Decision Tree',{},source=self.source('encoded_scaled'),seed=55,sample_limit=600,shared_ids=ids,shared_split_id=sid,experiment_mode='official')
        self.assertEqual(len(run['metadata']['features']),3)
        for _,p,cols in run['pipeline'].named_steps['preprocess'].transformers_:
            if 'scale' in getattr(p,'named_steps',{}):
                x=self.b.loc[ids['train'],cols].copy();x=x.fillna(x.median());np.testing.assert_allclose(p.named_steps['scale'].mean_,x.mean().to_numpy())
        self.assertNotEqual(run['metadata']['split_hashes']['fit'],self.info['fit_hash'])
    def test_materialized_clean_keeps_unfitted_parent(self):
        raw=self.raw.copy();raw.loc[raw.index[0],'children']=np.nan;raw.loc[raw.index[0],'hotel']=np.nan
        p=save_pair(raw,raw,{'missing':{'children':{'method':'Mode'},'hotel':{'method':'Mode'}}},[],[],DATA_FILE.name,self.sha,True,self.root/'materialized',scaling=True,split_root=self.root/'splits_materialized',materialize=True)
        a,b,m,cfg=load_pair(p);self.assertTrue(pd.isna(b.loc[raw.index[0],'children']))
        published=pd.read_csv(p/'hotel_booking_clean_34.csv',low_memory=False);self.assertEqual(len(published),len(b));self.assertFalse(published.children.isna().any())
        self.assertIn('base_files',m);verify_export(p,'clean34');self.assertFalse(pd.read_csv(p/VARIANTS['scaled'][0]).hotel.isna().any());archive_csv(p,'clean34');load_pair(p)
    def test_z_archive_preserves_lineage(self):
        archive_csv(self.folder,'encoded');self.assertNotIn('encoded',[v['kind'] for v in csv_catalog(self.folder)])
        self.assertTrue((self.folder/'.trash'/VARIANTS['encoded'][0]).is_file())
        archive_csv(self.folder,'clean34');self.assertNotIn('clean34',[v['kind'] for v in csv_catalog(self.folder)])
        a,b,_,_=load_pair(self.folder);self.assertEqual(frame_hash(b),frame_hash(self.b));verify_export(self.folder,'scaled')
