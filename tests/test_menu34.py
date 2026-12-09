"""Menu 03/04: simultaneous analysis, automatic reuse and Top K training."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from config.settings import DATA_FILE
from core.features.analysis import (METHODS,analyze,analyze_all,candidates,resolve_ranking,
    training_candidates,top_k_features,ranked_eligible,partitions)
from core.training.engine import train_experiment,id_hash
from core.training.pipeline import ALGORITHMS
from core.selection.analysis import importance
from services.dataset_service import save_pair,load_pair,digest,verify_export
from services.transform_export_service import VARIANTS

class Menu34Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.raw=pd.read_csv(DATA_FILE,low_memory=False).sample(900,random_state=42).sort_index()
        cls.folder=save_pair(cls.raw,cls.raw,{},[],[],DATA_FILE.name,digest(DATA_FILE),True,cls.root/'processed',encoding=True,scaling=True,split_root=cls.root/'splits')
        cls.a,cls.b,cls.meta,cls.cfg=load_pair(cls.folder)
        cls.settings={'test':20,'val':20,'seed':42,'grouped':True,'limit':700}
        cls.source={'kind':'raw','name':DATA_FILE.name,'experiment_mode':'standard'}
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_all_methods_share_fit_and_preserve_calculations(self):
        f=candidates(self.raw)
        with patch('core.features.analysis.partitions',wraps=partitions) as split:
            results=analyze_all(self.raw,self.source,'raw',None,self.settings,f)
            self.assertEqual(split.call_count,1)
        self.assertEqual(tuple(results),METHODS)
        for m in METHODS:
            r=results[m];self.assertEqual(len(r['ranking']),len(f))
            for part in r['ids']:np.testing.assert_array_equal(r['ids'][part],results['Pearson']['ids'][part])
            mat,rank=analyze(self.raw,r['ids']['fit'],f,m)
            pd.testing.assert_frame_equal(r['matrix'],mat);pd.testing.assert_frame_equal(r['ranking'],rank)
            changed=self.raw.copy();other=changed.index.difference(r['ids']['fit']);changed.loc[other,'lead_time']=99999;changed.loc[other,'is_canceled']=1-changed.loc[other,'is_canceled']
            mat2,rank2=analyze(changed,r['ids']['fit'],f,m)
            pd.testing.assert_frame_equal(mat,mat2);pd.testing.assert_frame_equal(rank,rank2)
    def test_automatic_reuse_and_recompute(self):
        f=candidates(self.raw);results=analyze_all(self.raw,self.source,'raw',None,self.settings,f)
        for method in METHODS:
            with patch('core.features.analysis.analyze',side_effect=AssertionError('Must reuse')):
                r,origin=resolve_ranking(self.raw,self.source,'raw',None,self.settings,method,f,results)
                self.assertIs(r,results[method]);self.assertEqual(origin,'menu03')
                r2,origin2=resolve_ranking(self.raw,self.source,'raw',None,self.settings,method,f,None,r)
                self.assertIs(r2,r);self.assertEqual(origin2,'menu04')
            new={**self.settings,'seed':43,'limit':600}
            r3,origin3=resolve_ranking(self.raw,self.source,'raw',None,new,method,f,results,r)
            self.assertEqual(origin3,'computed');self.assertNotEqual(r3['sig'],r['sig']);self.assertNotEqual(id_hash(r3['ids']['fit']),id_hash(r['ids']['fit']))
    def test_six_sources_five_algorithms_three_rankings_and_all(self):
        params={'Logistic Regression':{'max_iter':1000},'KNN':{'n_neighbors':3},'Decision Tree':{'max_depth':4},'Random Forest':{'n_estimators':10,'max_depth':4},'SVM':{'variant':'LinearSVC','max_iter':5000}}
        n=0
        for kind in ('raw','clean36','clean34',*VARIANTS):
            df={'raw':self.raw,'clean36':self.a}.get(kind,self.b)
            mode='standard' if kind in ('raw','clean36') else 'official'
            src={'kind':kind,'name':DATA_FILE.name,'experiment_mode':mode}
            pair=None if kind=='raw' else (self.raw,self.b,self.meta)
            if kind in VARIANTS:
                entry,_=verify_export(self.folder,kind);src.update(name=entry['filename'],variant=kind,export_sha256=entry['sha256'],export_fit_hash=entry['fit_hash'],version_id=self.meta['version_id'],common_hash=self.meta['common_hash'],raw_hash=self.meta['raw_hash'],pair_hashes=self.meta['hashes'])
            f=candidates(df,mode);eligible=training_candidates(df,mode)
            results=analyze_all(df,src,kind,pair,self.settings,f,root=self.root/'splits')
            for method in (*METHODS,'all'):
                r=results[method if method!='all' else 'Pearson'];chosen=eligible if method=='all' else top_k_features(r['ranking'],eligible,3)
                if method!='all':self.assertEqual(set(chosen),set(ranked_eligible(r['ranking'],eligible).head(3)['Thuộc tính']))
                for alg in ALGORITHMS:
                    with self.subTest(kind=kind,method=method,algorithm=alg):
                        run=train_experiment(df,chosen,alg,params[alg],source=src,sample_limit=700,experiment_mode=mode,shared_ids=r['ids'] if pair else None,shared_split_id=r['sid'])
                        self.assertEqual(list(run['pipeline'].feature_names_in_),chosen)
                        self.assertEqual(run['metadata']['split_hashes'],{p:id_hash(v) for p,v in r['ids'].items()})
                        if method=='Mutual Information':
                            pi,_=importance(run,run['pipeline'],df,40,2)
                            self.assertEqual(set(pi['Thuộc tính']),set(chosen))
                        n+=1
        self.assertEqual(n,120)
