import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
import json

def dataset(seed=7, machines=60, samples=100):
    rng=np.random.default_rng(seed); X=[]; y=[]; groups=[]
    for machine in range(machines):
        offset=rng.normal(0,.5)
        for t in range(samples):
            age=t/(samples-1); fault=int(age>rng.uniform(.65,1.1))
            X.append([35+15*age+5*fault+offset+rng.normal(0,3),
                      1+1.5*age+1.2*fault+rng.normal(0,.4),
                      5+2*age+.8*fault+rng.normal(0,.5)])
            y.append(fault);groups.append(machine)
    return np.array(X),np.array(y),np.array(groups)
def train(seed=7):
    x,y,g=dataset(seed)
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(x,y,g))
    assert not set(g[a])&set(g[b])
    model=RandomForestClassifier(n_estimators=100,max_depth=8,random_state=seed,class_weight="balanced")
    model.fit(x[a],y[a]); pred=model.predict(x[b])
    result={"data":"synthetic","train_machines":len(set(g[a])),"test_machines":len(set(g[b])),
            "confusion":confusion_matrix(y[b],pred,labels=[0,1]).tolist(),
            "report":classification_report(y[b],pred,output_dict=True,zero_division=0)}
    return model,result

if __name__=="__main__":
    _,result=train()
    print(json.dumps(result,indent=2))
