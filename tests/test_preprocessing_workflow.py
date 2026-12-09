import unittest,tempfile
from pathlib import Path
import pandas as pd
from config.settings import DATA_FILE
from core.preprocessing import workflow as w
from core.data.data_dictionary import LEAK
from services.dataset_service import save_pair,load_pair,digest,pair_frames
from core.training.split_manager import shared_split
from core.training.engine import train_experiment

class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=pd.read_csv(DATA_FILE,low_memory=False);cls.sha=digest(DATA_FILE)
    def new(self,full=False):
        p=w.start(self.raw if full else self.raw.sample(1500,random_state=42));w.advance(p);return p
    def choices(self,df):
        methods={'company':'No Company','agent':'No Agent','country':'Unknown','children':'Median'}
        return {c:{'method':methods.get(c,'Giữ nguyên')} for c in df.columns[df.isna().any()]}
    def test_batch_and_undo(self):
        p=self.new();original=p['df'];plan=w.plan_missing(original,self.choices(original));candidate,cfg,_,_=w.preview(p,plan)
        self.assertIs(p['df'],original);self.assertEqual(p['step'],1);w.advance(p,plan);pd.testing.assert_frame_equal(p['df'],candidate);self.assertEqual(p['config'],cfg)
        w.advance(p,w.plan_duplicate(p['df'],list(p['df']),'Giữ tất cả'));w.back(p);self.assertEqual(p['step'],2);w.back(p);self.assertEqual(p['step'],1);self.assertIs(p['df'],original);self.assertEqual(p['config']['missing'],{});self.assertEqual(p['actions'],[])
    def test_invalid_choices_atomic(self):
        p=self.new();before=p['df'];c=self.choices(before);c.pop(next(iter(c)))
        with self.assertRaises(ValueError):w.plan_missing(before,c)
        with self.assertRaises(ValueError):w.advance(p,[({'kind':'drop_rows','indices':list(before.index)},None,'invalid')])
        self.assertIs(p['df'],before);self.assertEqual(p['step'],1)
    def test_duplicates_require_confirmation(self):
        df=pd.DataFrame({'x':[1,1,2]},index=[3,5,8])
        with self.assertRaises(ValueError):w.plan_duplicate(df,['x'],'Giữ bản đầu')
        plan=w.plan_duplicate(df,['x'],'Giữ bản đầu',confirmed=True);self.assertEqual(plan[0][0]['indices'],[5]);self.assertEqual(w.plan_duplicate(df,['x'],'Giữ tất cả')[0][0],None)
    def test_overlapping_rules(self):
        p=self.new();w.advance(p,w.plan_missing(p['df'],self.choices(p['df'])));w.advance(p);df=p['df'];m=w.rule_masks(df);rules=['Tổng số khách = 0','Giá phòng âm','Giá phòng = 0'];expected=set().union(*(set(df.index[m[r]]) for r in rules));w.advance(p,w.plan_outlier(df,rules,{},True));self.assertEqual(set(df.index)-set(p['df'].index),expected);self.assertEqual(sum(r['Dòng trước']-r['Dòng sau'] for r in p['log']),len(expected))
    def test_auto_skip(self):
        df=self.raw.dropna().head(20).copy();p=w.start(df);w.advance(p);w.auto_skip(p);self.assertGreaterEqual(p['step'],2);self.assertIn('tự bỏ qua',p['log'][1]['Thao tác'])
    def test_full_workflow_saved_and_training(self):
        p=self.new(True);w.advance(p,w.plan_missing(p['df'],self.choices(p['df'])));w.advance(p,w.plan_duplicate(p['df'],list(p['df']),'Giữ tất cả'));w.advance(p,w.plan_outlier(p['df'],['Tổng số khách = 0','Giá phòng âm'],{'lead_time':{'method':'Capping','detection':'IQR','factor':1.5}},True));w.advance(p,leak_selection=['reservation_status']);pair_frames(p['raw'],p['df']);w.advance(p);self.assertEqual(p['step'],6)
        # Two new read-only steps must not alter the saved CSV or actions.
        clean=p['df'];cfg=p['config'].copy();acts=list(p['actions']);w.advance(p,[(None,None,'One-Hot preview')]);w.advance(p,[(None,None,'StandardScaler preview')]);self.assertEqual(p['step'],8);self.assertIs(p['df'],clean);self.assertEqual(p['config'],cfg);self.assertEqual(p['actions'],acts)
        with tempfile.TemporaryDirectory() as t:
            folder=save_pair(p['raw'],p['df'],p['config'],p['actions'],p['log'],DATA_FILE.name,self.sha,True,Path(t)/'processed',leak_selection=p['leak_selection']);a,b,m,cfg=load_pair(folder)
            self.assertEqual(a.shape,(119209,36));self.assertEqual(b.shape,(119209,34));self.assertEqual(len(pd.read_csv(folder/'removed_rows.csv')),181);self.assertEqual(a.children.isna().sum(),4);self.assertEqual(cfg['config']['missing']['children']['method'],'Median');self.assertEqual(cfg['config']['outliers']['lead_time']['method'],'Capping');pd.testing.assert_frame_equal(a.drop(columns=sorted(LEAK)),b)
            extra=folder/m['optional_research_csv'];self.assertEqual(pd.read_csv(extra).shape,(119209,35));sid,z=shared_split(self.raw,b,m,sample_limit=1500,root=Path(t)/'splits');r=train_experiment(b,['hotel','lead_time','children','adults'],'Decision Tree',{'max_depth':5},cfg['config'],cfg['cleaning_actions'],{'kind':'clean34'},sample_limit=1500,experiment_mode='official',shared_ids={k:z['clean_'+k] for k in ('fit','train','test','validation')},shared_split_id=sid);self.assertEqual(r['metadata']['dataset_hash'],m['common_hash']);self.assertEqual(digest(DATA_FILE),self.sha)
            extra.write_bytes(extra.read_bytes()+b'\n')
            with self.assertRaises(ValueError):load_pair(folder)
if __name__=='__main__':unittest.main()
