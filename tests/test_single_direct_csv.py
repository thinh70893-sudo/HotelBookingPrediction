"""Menu 02/04: one named output, direct model fit, exact inference replay."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from config.settings import DATA_FILE
from core.data.data_dictionary import LEAK,PRIVATE
from core.features.analysis import analyze,top_k_features,training_candidates
from core.training.engine import train_experiment
from core.training.split_manager import shared_split,PARTS
from core.selection.analysis import importance,transformed_importance,input_schema
from services.dataset_service import digest,load_pair,csv_catalog,verify_export,archive_csv
from services.single_csv_service import SingleReview,direct_source,safe_name,split_args,DEFAULT_SPLIT
from services.model_storage import save_run
from services.prediction_service import open_model,recover_source,verify_saved_partition
from services.comparison_service import build_comparison

ALGS=[('Logistic Regression',{'max_iter':500}),('KNN',{'n_neighbors':5}),('Decision Tree',{'max_depth':5}),('Random Forest',{'n_estimators':5}),('SVM',{'variant':'LinearSVC','max_iter':3000})]

class SingleCSVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=pd.read_csv(DATA_FILE,low_memory=False).sample(650,random_state=42).sort_index();cls.sha=digest(DATA_FILE)
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
    def draft(self,name,enc=False,scale=False,leak=None,cfg=None,raw=None,settings=None):
        raw=self.raw if raw is None else raw;stage=SingleReview(raw,raw,cfg or {},[],[],DATA_FILE.name,self.sha,sorted(LEAK) if leak is None else leak,enc,scale,name,settings,self.root/'processed',self.root/'splits');self.addCleanup(stage.close);return stage
    def publish(self,stage,raw=None):
        raw=self.raw if raw is None else raw;entry=stage.entry('single');expected=digest(stage.folder/entry['filename']);folder=stage.publish(True,True);self.assertEqual(len(csv_catalog(folder)),1);self.assertEqual(digest(verify_export(folder,'single')[1]),expected)
        a,b,m,cfg=load_pair(folder);sid,parts=shared_split(raw,b,m,*split_args(m['transform']['settings']),root=self.root/'splits');ids={k:parts['clean_'+k] for k in PARTS};df=a.drop(columns=cfg['leak_selection']);src=direct_source(folder,m,'official' if len(cfg['leak_selection'])==2 else 'standard');return folder,df,m,cfg,sid,ids,src
    def train(self,pack,features,alg='Decision Tree',params=None):
        folder,df,m,cfg,sid,ids,src=pack
        return train_experiment(df,features,alg,params or {},cfg['config'],cfg['cleaning_actions'],src,*split_args(src['split_settings']),experiment_mode=src['experiment_mode'],shared_ids=ids,shared_split_id=sid,direct_folder=folder)
    def test_20_model_configurations(self):
        runs=[]
        for enc,scale in [(False,False),(True,False),(False,True),(True,True)]:
            pack=self.publish(self.draft(f'custom_{enc}_{scale}',enc,scale));folder,df,m,cfg,sid,ids,src=pack
            f=['hotel','lead_time','adults','children','previous_cancellations','agent']
            for alg,params in ALGS:
                with self.subTest(enc=enc,scale=scale,algorithm=alg):
                    run=self.train(pack,f,alg,params);detail=run['metadata']['direct_training'];self.assertEqual(detail['training_input'],'direct_csv');self.assertEqual(detail['input_columns'],run['pipeline'].named_steps['model'].n_features_in_)
                    if enc and scale:self.assertEqual(detail['residual_steps'],{})
                    rid=save_run(run,alg,root=self.root/'models');r=open_model(rid,self.root/'models');np.testing.assert_array_equal(r['pipeline'].predict(df.loc[ids['test'],f]),run['predictions'].query("partition=='test'").y_pred)
                    if alg=='Decision Tree':
                        runs.append(rid);self.assertEqual(len(importance(run,run['pipeline'],df,30,2)[0]),len(f));self.assertEqual(len(transformed_importance(run,run['pipeline'],df,30,2,grouped=False)[0]),detail['input_columns'])
        self.assertEqual(build_comparison(runs,self.root/'models',mode='performance')['status'],'comparable')
    def test_names_preview_and_partial_leak(self):
        for invalid in ('','../other','CON','hotel_booking.csv','bad:thing'):
            with self.assertRaises(ValueError):safe_name(invalid)
        stage=self.draft('Kết quả.csv',True,True,['reservation_status']);entry=stage.entry('single');self.assertEqual(entry['filename'],'Kết quả.csv');self.assertEqual(len(stage.choices),1);self.assertEqual(len(stage.page('single',1,50)),50)
        with self.assertRaises(ValueError):stage.publish(False,True)
        pack=self.publish(stage);folder,df,m,cfg,sid,ids,src=pack
        self.assertNotIn('reservation_status',df);self.assertIn('reservation_status_date',df)
        with self.assertRaises(ValueError):self.draft('KẾT QUẢ',False,False)
        run=self.train(pack,['hotel','lead_time']);rid=save_run(run,'partial',root=self.root/'models');r=open_model(rid,self.root/'models');archive_csv(folder,'single');recovered=recover_source(r,processed_root=self.root/'processed');pd.testing.assert_frame_equal(recovered,df)
        self.assertEqual(digest(DATA_FILE),self.sha)
    def test_fit_only_top_k_and_mismatch(self):
        settings={**DEFAULT_SPLIT,'seed':17,'limit':400};pack=self.publish(self.draft('combo',True,True,settings=settings));folder,df,m,cfg,sid,ids,src=pack
        fields=training_candidates(df,'official');_,rank=analyze(df,ids['fit'],fields,'Mutual Information',17);features=top_k_features(rank,fields,5)
        # Already exported transformations must not be fitted again.
        with patch('core.training.direct_csv.clone',side_effect=AssertionError('Unexpected residual fit')):run=self.train(pack,features)
        detail=run['metadata']['direct_training'];self.assertEqual(len(detail['feature_column_map']),5);self.assertEqual(detail['residual_steps'],{});self.assertEqual(detail['frozen_fit_hash'],src['export_fit_hash'])
        with self.assertRaises(ValueError):train_experiment(df,features,'Decision Tree',{},cfg['config'],[],src,seed=42,experiment_mode='official',shared_ids=ids,shared_split_id=sid,direct_folder=folder)
        self.assertEqual(len(pd.read_csv(folder/src['name'],usecols=['is_canceled'])),len(self.raw))
    def test_cleaning_and_scale_values(self):
        raw=self.raw.copy();raw.loc[raw.index[0],'children']=np.nan;raw.loc[raw.index[1],'lead_time']=np.nan
        cfg={'missing':{'children':{'method':'Mode'}},'outliers':{'lead_time':{'method':'Capping','detection':'IQR','factor':1.5}}}
        for enc,scale in [(False,False),(True,True)]:
            pack=self.publish(self.draft(f'clean_{scale}',enc,scale,cfg=cfg,raw=raw),raw);folder,df,m,conf,sid,ids,src=pack
            out=pd.read_csv(folder/src['name'],float_precision='round_trip');self.assertFalse(out.children.isna().any());self.assertEqual(bool(out.lead_time.isna().any()),not scale)
            run=self.train(pack,['hotel','lead_time','children']);self.assertEqual(len(input_schema(run,run['pipeline'])['features']),3)
            if scale:
                pre=run['pipeline'].named_steps['preprocess'];t=pre.named_transformers_['f1'];self.assertAlmostEqual(float(t.named_steps['scale'].mean_[0]),float(t[:-1].transform(df.loc[ids['fit'],['lead_time']]).mean()))
    def test_modified_csv_rejected(self):
        pack=self.publish(self.draft('tamper',True,True));folder,df,m,cfg,sid,ids,src=pack
        with (folder/src['name']).open('a') as f:f.write('\n')
        with self.assertRaises(ValueError):self.train(pack,['hotel','lead_time'])

if __name__=='__main__':unittest.main()
