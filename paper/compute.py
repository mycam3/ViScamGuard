import json, sys, time, numpy as np
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]/'src'))
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix
from scamguard.baseline import TfidfLR
from scamguard.data import *
from scamguard.redflags import rule_score
from scamguard.pipeline import ScamGuard
from scamguard.text import normalize
raw_t,raw_y=load_real('train'); t,y=dedup(raw_t,raw_y); (a,b),(c,d)=train_val_split(t,y,0.15,seed=0)
te,tey=load_real('test'); ted,tedy=remove_overlap(te,tey,raw_t)
lr_real=TfidfLR().fit(a,b)
g=ScamGuard()
out={}
curves={}
for name,fn in [("Rules",lambda x:np.array([rule_score(s) for s in x])),("TF-IDF+LR (real)",lr_real.predict_proba),
                ("TF-IDF+LR (real+synth)",g.lr.predict_proba),("PyTorch fastText (real+synth)",g.ft.predict_proba),
                ("Ensemble",lambda x:g.scores(x)[0])]:
    s=fn(ted); p,r,_=precision_recall_curve(tedy,s); curves[name]={"p":p.tolist(),"r":r.tolist(),"ap":float(average_precision_score(tedy,s))}
ens=g.scores(ted)[0]; cm=confusion_matrix(tedy,(ens>=g.threshold).astype(int)).tolist()
# top features of LR real
feats=lr_real.pipe.named_steps['feats']; coef=lr_real.pipe.named_steps['clf'].coef_[0]; names=feats.get_feature_names_out()
w=[(n.split('__',1)[1],float(cf)) for n,cf in zip(names,coef) if n.startswith('word__')]
w.sort(key=lambda x:x[1])
# lengths
L={"pos":[len(s) for s,l in zip(raw_t,raw_y) if l==1],"neg":[len(s) for s,l in zip(raw_t,raw_y) if l==0]}
json.dump({"curves":curves,"cm":cm,"thr":g.threshold,"top_pos":w[-12:],"top_neg":w[:12],"len":L,
  "counts":{"train_pos":sum(raw_y),"train_neg":len(raw_y)-sum(raw_y),"test_pos":sum(tey),"test_neg":len(tey)-sum(tey)}},open(str(__import__('pathlib').Path(__file__).resolve().parent/'fig_data.json'),'w'))
print(cm, g.threshold, {k:round(v['ap'],3) for k,v in curves.items()})
print(w[-12:]); print(w[:12])
