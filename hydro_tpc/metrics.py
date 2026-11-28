import math
import numpy as np
from sklearn.metrics import f1_score,average_precision_score
def exact_macro_f1(labels,weights,scores):
    """Weighted binary macro F1 over all attainable score thresholds, O(n log n).
    Ties stay together; tie-breaking chooses fewer predicted positives.
    This diagnostic optimizes on development labels, NOT a deployable test rule.
    """
    y=np.asarray(labels,dtype=np.int64);w=np.asarray(weights,dtype=np.float64);s=np.asarray(scores,dtype=np.float64)
    assert y.ndim==w.ndim==s.ndim==1 and len(y)==len(w)==len(s) and len(y)>0
    assert np.isfinite(w).all() and np.isfinite(s).all() and (w>=0).all() and np.isin(y,[0,1]).all()
    positive=w[y==1].sum();negative=w[y==0].sum()
    assert positive>0 and negative>0,'Audit expects both weighted classes'
    order=np.argsort(-s,kind='stable');sy=y[order];sw=w[order];ss=s[order]
    ends=np.flatnonzero(np.r_[ss[:-1]!=ss[1:],True])
    tp=np.r_[0.,np.cumsum(sw*sy)[ends]];fp=np.r_[0.,np.cumsum(sw*(1-sy))[ends]]
    fn=np.maximum(0,positive-tp);tn=np.maximum(0,negative-fp)
    f1=.5*((2*tp)/(2*tp+fp+fn)+(2*tn)/(2*tn+fp+fn))
    j=int(np.argmax(f1));k=0 if j==0 else int(ends[j-1])+1
    threshold=float(np.nextafter(ss[0],np.inf)) if k==0 else float(ss[k-1])
    prob=1/(1+math.exp(-threshold)) if threshold>=0 else math.exp(threshold)/(1+math.exp(threshold))
    return dict(macro_f1=float(f1[j]),threshold_logit=threshold,threshold_probability=prob,predicted_positive_count=k)


def tensor_development_metrics(graph,logits,budget=.1):
    # Lazy import retains the prior AP definition rather than changing ranking
    # metrics as part of a classification-threshold correction.
    
    y=graph['labels'].detach().cpu().numpy().astype(int)
    w=graph['weights'].detach().cpu().numpy();s=logits.detach().cpu().numpy()
    exact=exact_macro_f1(y,w,s);pred=s.astype(np.float64)>=exact['threshold_logit']
    k=max(1,int(np.ceil(len(y)*budget)));chosen=np.argsort(-s,kind='stable')[:k]
    recall=float(w[chosen][y[chosen]>0].sum()/max(1e-12,w[y>0].sum()))
    return dict(macro_f1=exact['macro_f1'],threshold_logit=exact['threshold_logit'],threshold=exact['threshold_probability'],
                positive_f1=float(f1_score(y,pred,sample_weight=w,zero_division=0)),ap=float(average_precision_score(y,logits.detach().sigmoid().cpu().numpy(),sample_weight=w)),weighted_recall_at_10pct=recall)

