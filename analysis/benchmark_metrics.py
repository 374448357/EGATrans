import numpy as np
from sklearn.metrics import roc_auc_score

def metrics(task, y, score, weight=None):
    y, score = np.asarray(y, float), np.asarray(score, float)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, float)
    assert np.isfinite(y).all() and np.isfinite(score).all() and w.sum() > 0
    mass = w.sum()
    if task == 'classification':
        pred = score >= .5
        pos = y == 1
        tp, fp = w[pos & pred].sum(), w[~pos & pred].sum()
        tn, fn = w[~pos & ~pred].sum(), w[pos & ~pred].sum()
        denom = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        return dict(AUC=float(roc_auc_score(y, score, sample_weight=w)) if w[pos].sum() and w[~pos].sum() else None,
            ACC=float((tp+tn)/mass), F1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,
            MCC=float((tp*tn-fp*fn)/denom) if denom else 0.)
    error = score-y
    a, b = y-np.dot(w,y)/mass, score-np.dot(w,score)/mass
    denom = np.sqrt(np.dot(w,a*a)*np.dot(w,b*b))
    eligible = y[:,None] > y[None,:]
    concordance = (score[:,None] > score[None,:]).astype(float) + .5*(score[:,None] == score[None,:])
    pairs = float(w @ eligible.astype(float) @ w)
    return dict(RMSE=float(np.sqrt(np.dot(w,error*error)/mass)), MAE=float(np.dot(w,np.abs(error))/mass),
        Pearson=float(np.dot(w,a*b)/denom) if denom else None,
        C_index=float(w @ (concordance*eligible) @ w / pairs) if pairs else None)
