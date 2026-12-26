"""Grouped operating-point study on synthetic telemetry only."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from maintenance import dataset

FEATURES = ("temperature_like", "vibration_like", "current_like")
THRESHOLDS = np.linspace(0, 1, 101)

def split_groups(x, y, groups, seed=7):
    """60% training, 20% validation, 20% independent test, by machine."""
    train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.4,
                        random_state=seed).split(x, y, groups))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.5,
                  random_state=seed+1).split(x[rest], y[rest], groups[rest]))
    val, test = rest[a], rest[b]
    sets = [set(groups[i]) for i in (train, val, test)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError("machine overlap")
    return train, val, test

def point(y, score, threshold, fn_cost=5, fp_cost=1):
    y, score = np.asarray(y), np.asarray(score)
    if y.shape != score.shape or y.ndim != 1 or not y.size:
        raise ValueError("expected matching nonempty one-dimensional arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(score).all() or ((score<0)|(score>1)).any():
        raise ValueError("invalid label or score")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold outside 0..1")
    if not np.isfinite([fn_cost, fp_cost]).all() or min(fn_cost, fp_cost)<0:
        raise ValueError("cost must be finite and nonnegative")
    pred = score >= threshold
    tp, fp = int(np.sum(pred & (y==1))), int(np.sum(pred & (y==0)))
    tn, fn = int(np.sum(~pred & (y==0))), int(np.sum(~pred & (y==1)))
    return {"threshold":float(threshold), "tn":tn,"fp":fp,"fn":fn,"tp":tp,
            "precision":tp/(tp+fp) if tp+fp else 0.,
            "recall":tp/(tp+fn) if tp+fn else 0.,
            "false_positive_rate":fp/(fp+tn) if fp+tn else 0.,
            "cost":float(fn_cost*fn+fp_cost*fp)}

def select_threshold(y, score, fn_cost=5, fp_cost=1):
    """Choose solely from validation data; ties prefer higher threshold."""
    return min((point(y,score,t,fn_cost,fp_cost) for t in THRESHOLDS),
               key=lambda r:(r["cost"],-r["threshold"]))

def score_metrics(y, score):
    return {"roc_auc":float(roc_auc_score(y,score)),
            "average_precision":float(average_precision_score(y,score)),
            "brier_score":float(brier_score_loss(y,score))}

def perturb(x, seed=31):
    """Illustrative sensor offsets and noise, not a field-derived failure model."""
    rng = np.random.default_rng(seed)
    return x + np.array([4., .4, -.35]) + rng.normal(0,[2.,.25,.25],x.shape)

def run(seed=7):
    x,y,g=dataset(seed)
    train,val,test=split_groups(x,y,g,seed)
    model=RandomForestClassifier(n_estimators=100,max_depth=8,
              random_state=seed,class_weight="balanced",n_jobs=1)
    model.fit(x[train],y[train])
    p=lambda xx:model.predict_proba(xx)[:,1]
    pv,pt,ps=p(x[val]),p(x[test]),p(perturb(x[test]))
    chosen=select_threshold(y[val],pv)
    t=chosen["threshold"]
    results={
      "scope":"synthetic only; illustrative costs and shifted sensors",
      "seed":seed,"fn_cost":5,"fp_cost":1,
      "groups":{k:sorted(map(int,set(g[i]))) for k,i in zip(("train","validation","test"),(train,val,test))},
      "sample_counts":{k:len(i) for k,i in zip(("train","validation","test"),(train,val,test))},
      "validation_selected":chosen,
      "test_default":point(y[test],pt,.5),
      "test_selected":point(y[test],pt,t),
      "shifted_test_selected":point(y[test],ps,t),
      "test_score_quality":score_metrics(y[test],pt),
      "shifted_score_quality":score_metrics(y[test],ps),
      "feature_importance":dict(zip(FEATURES,map(float,model.feature_importances_))),
      "validation_curve":[point(y[val],pv,t) for t in THRESHOLDS]
    }
    return results

def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    curve=results["validation_curve"]
    ax[0].plot([r["threshold"] for r in curve],[r["cost"] for r in curve],color="#156b7a")
    ax[0].axvline(results["validation_selected"]["threshold"],color="#b74d22",ls="--",label="Selected on validation")
    ax[0].set(xlabel="Fault-score threshold",ylabel="Illustrative error cost",title="Validation operating point")
    ax[0].legend()
    names=["Nominal\n0.50","Nominal\nselected","Shifted\nselected"]
    data=[results[k] for k in ("test_default","test_selected","shifted_test_selected")]
    pos=np.arange(3)
    ax[1].bar(pos-.18,[r["fn"] for r in data],.36,label="False negatives",color="#b74d22")
    ax[1].bar(pos+.18,[r["fp"] for r in data],.36,label="False positives",color="#156b7a")
    ax[1].set_xticks(pos,names);ax[1].set(ylabel="Samples",title="Held-out test errors");ax[1].legend()
    fig.suptitle("Predictive maintenance | synthetic data only",fontweight="bold")
    fig.savefig(out,dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("evidence"))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    results=run()
    (a.output/"operating_point.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    plot(results,a.output/"operating_point.png")
    print(json.dumps({k:v for k,v in results.items() if k!="validation_curve"},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
