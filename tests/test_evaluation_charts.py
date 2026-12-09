import unittest
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
from sklearn.inspection import permutation_importance
from config.settings import DATA_FILE
from core.training.engine import train_experiment
from core.comparison.evaluation_charts import roc_figure,importance_figure
from core.selection.analysis import importance

class EvaluationChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=pd.read_csv(DATA_FILE,low_memory=False);cls.runs=[]
        for alg,params in [('Logistic Regression',{'max_iter':500}),('KNN',{'n_neighbors':5}),('Decision Tree',{'max_depth':5}),('Random Forest',{'n_estimators':10,'max_depth':5}),('SVM',{'variant':'LinearSVC','max_iter':3000})]:
            features=['hotel','lead_time','adults','previous_cancellations'] if alg!='KNN' else ['hotel','lead_time','adults']
            kwargs={'shared_ids':cls.runs[0]['ids']} if cls.runs else {}
            cls.runs.append(train_experiment(cls.df,features,alg,params,sample_limit=800,**kwargs))

    def test_roc_each_and_combined(self):
        entries=[(r['metadata']['algorithm'],r) for r in self.runs]
        for part,short in [('Testing','test'),('Validation','validation'),('Training','train')]:
            fig,summary,points=roc_figure(entries,part)
            self.assertEqual(len(fig.data),6);self.assertEqual(list(fig.layout.xaxis.range),[0,1]);self.assertEqual(list(fig.layout.yaxis.range),[0,1]);self.assertEqual(fig.data[-1].line.dash,'dash')
            for i,(label,r) in enumerate(entries):
                p=r['predictions'].query('partition==@short');x,y,_=roc_curve(p.y_true,p.y_score)
                self.assertAlmostEqual(summary.iloc[i]['ROC-AUC'],roc_auc_score(p.y_true,p.y_score));np.testing.assert_allclose(fig.data[i].x,x);np.testing.assert_allclose(fig.data[i].y,y)
                self.assertIn('AUC=',fig.data[i].name);self.assertEqual(len(roc_figure([(label,r)],part)[0].data),2)
                self.assertEqual(len(points[points['Mô hình']==label]),len(x))

    def test_legacy_or_invalid_scores(self):
        r=self.runs[0];old={**r,'predictions':r['predictions'].drop(columns='y_score')};f,s,p=roc_figure([('Cũ',old)],'Testing');self.assertEqual(len(f.data),0);self.assertTrue(p.empty);self.assertTrue(pd.isna(s.iloc[0]['ROC-AUC']))

    def test_importance_each_against_sklearn(self):
        for r in self.runs:
            pipe=r['pipeline'];ids=np.sort(r['ids']['test']);chosen=np.random.default_rng(42).choice(ids,size=min(len(ids),60),replace=False);x=self.df.loc[chosen,r['metadata']['features']];y=self.df.loc[chosen,'is_canceled'];before=pipe.predict(x)
            f,meta=importance(r,pipe,self.df,60,2);direct=permutation_importance(pipe,x,y,scoring='f1',n_repeats=2,random_state=42,n_jobs=1)
            np.testing.assert_allclose(f.set_index('Thuộc tính').loc[x.columns,'Mức giảm F1 trung bình'],direct.importances_mean)
            np.testing.assert_allclose(f.set_index('Thuộc tính').loc[x.columns,'Độ lệch chuẩn'],direct.importances_std)
            self.assertEqual(set(f['Thuộc tính']),set(x.columns));self.assertEqual(meta['partition'],'Testing');fig=importance_figure(f,r['metadata']['algorithm']);self.assertEqual(list(fig.data[0].y),list(f['Thuộc tính']));self.assertEqual(fig.layout.yaxis.autorange,'reversed');np.testing.assert_array_equal(before,pipe.predict(x))

    def test_negative_importance_not_hidden(self):
        f=pd.DataFrame({'Thuộc tính':['a','b'],'Mức giảm F1 trung bình':[.05,-.1],'Độ lệch chuẩn':[.02,.03]});fig=importance_figure(f,'Test');self.assertLess(fig.layout.xaxis.range[0],-.13);self.assertEqual(list(fig.data[0].x),[.05,-.1])
