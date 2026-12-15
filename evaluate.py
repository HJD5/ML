"""Сравнение моделей: обучение только на development, назначения на holdout без переобучения."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from model import fit, METHODS, prepare
from semantic import available

def evaluate(train, test):
    train,test=prepare(train),prepare(test)
    if 'reference_topic' not in train or 'reference_topic' not in test:
        raise ValueError('Evaluation requires reference_topic in both files.')
    if train.reference_topic.isna().any() or test.reference_topic.isna().any():
        raise ValueError('Evaluation requires complete reference_topic labels.')
    train_keys=set(zip(train.title.str.casefold(),train.abstract.str.casefold()))
    test_keys=set(zip(test.title.str.casefold(),test.abstract.str.casefold()))
    if train_keys & test_keys:
        raise ValueError('Training and holdout texts overlap.')
    if 'paper_id' in train and 'paper_id' in test and set(train.paper_id)&set(test.paper_id):
        raise ValueError('Training and holdout publication IDs overlap.')
    rows=[]
    predictions=[]
    fixed_k=train.reference_topic.nunique()
    for method in METHODS:
        if method=='semantic' and not available():
            continue
        for mode,k in [('auto',None),('fixed',fixed_k)]:
            model=fit(train,k=k,method=method)
            # transform/predict only: test data cannot modify TF-IDF, SVD, or centers.
            vectors=model.features.transform((test.title+' '+test.abstract).tolist())
            labels=model.estimator.predict(vectors)
            nonzero=(vectors.multiply(vectors).sum(axis=1).A1>1e-12 if hasattr(vectors,'multiply') else (vectors**2).sum(axis=1)>1e-12)
            rows.append(dict(method=method,mode=mode,clusters=model.metrics['clusters'],train_articles=len(train),
                             holdout_articles=len(test),train_ari=model.metrics['adjusted_rand_index'],
                             holdout_ari=adjusted_rand_score(test.reference_topic,labels),
                             holdout_without_features=int((~nonzero).sum()),
                             train_silhouette=model.metrics['silhouette_cosine']))
            prediction=test[['title','reference_topic']].copy()
            prediction['method']=method;prediction['mode']=mode;prediction['cluster']=labels+1
            predictions.append(prediction)
    return pd.DataFrame(rows),pd.concat(predictions,ignore_index=True)

if __name__=='__main__':
    root=Path(__file__).parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,default=root/'data'/'real_100_ru.csv')
    parser.add_argument('--test',type=Path,default=root/'data'/'final_100_ru.csv')
    parser.add_argument('--out',type=Path,default=root/'benchmark'/'rerun')
    args=parser.parse_args()
    scores,predictions=evaluate(pd.read_csv(args.train),pd.read_csv(args.test))
    args.out.mkdir(parents=True,exist_ok=True)
    scores.to_csv(args.out/'comparison.csv',index=False,encoding='utf-8-sig')
    predictions.to_csv(args.out/'holdout_predictions.csv',index=False,encoding='utf-8-sig')
    print(scores.to_string(index=False))
