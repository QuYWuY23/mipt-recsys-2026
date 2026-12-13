"""Independent CSV, raw history, saved-score, model and OOF provenance checks."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from recsys.data import sha256, write_json

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    r=json.loads((a.run/'summary.json').read_text(encoding='utf-8'))
    assert r['status'] in ['completed','smoke_completed']
    cfg=json.loads((a.run/'config.json').read_text(encoding='utf-8'))
    assert all(sha256(a.data/name)==digest for name,digest in r['input_sha256'].items())
    path=a.run/('smoke_submission.csv' if r['smoke'] else 'submission_R400.csv')
    assert sha256(path)==r['submission_sha256']
    csv=pd.read_csv(path,dtype={'user_id':'int32','item_id':str})
    sample=pd.read_csv(a.data/'sample_submission.csv')
    test=pd.read_csv(a.data/'test.csv')
    if r['smoke']:
        sample=sample[sample.user_id.isin(csv.user_id)]
    else:
        assert set(csv.user_id)==set(test.user_id)
    assert list(csv.columns)==['user_id','item_id'] and not csv.isna().any().any()
    assert csv.user_id.is_unique and csv.user_id.tolist()==sample.user_id.tolist()
    rec=np.array([[int(t) for t in s.split()] for s in csv.item_id])
    assert rec.shape==(len(csv),10) and (np.diff(np.sort(rec,axis=1),axis=1)>0).all()
    catalog=pd.read_parquet(a.data/'item_features.parquet',columns=['item_id']).item_id.to_numpy()
    assert np.isin(rec,catalog).all()
    pairs=pd.DataFrame({'user_id':np.repeat(csv.user_id.to_numpy(),10),'item_id':rec.ravel()})
    for name in ['train.csv','test.csv']:
        h=pd.read_csv(a.data/name,usecols=['user_id','item_id'])
        assert pairs.merge(h,on=['user_id','item_id']).empty, 'Already liked track'
    ids=np.load(a.run/'cache/final/catalog.npy')
    pool=np.load(a.run/'cache/final/candidates.npy',mmap_mode='r')
    positions=np.load(a.run/'final/positions.npy')
    scores=np.load(a.run/'final/short_scores.npy')
    replay=[]
    for items,cols,values in zip(pool,positions,scores):
        cols=cols[cols>=0]; decoded=ids[items[cols]]
        assert np.isfinite(values[:len(cols)]).all()
        assert np.isneginf(values[len(cols):]).all()
        # Full sort is intentionally independent of the production top-k helper.
        replay.append(decoded[np.lexsort((decoded,-values[:len(cols)]))[:10]])
    np.testing.assert_array_equal(rec,np.asarray(replay))
    from catboost import CatBoostRanker
    for name,features in [('H1',30),('R400',41)]:
        model=CatBoostRanker();model.load_model(str(a.run/f'final/{name}/best.cbm'))
        assert model.tree_count_==r['trees'] and len(model.feature_names_)==features
        assert model.get_all_params()['random_seed']==42
    for cutoff in r['ranker_train_cutoffs']:
        prov=json.loads((a.run/f'oof/{cutoff}/provenance.json').read_text(encoding='utf-8'))
        assert prov['teacher_label_max']<=cutoff and prov['neural_history_max']<=cutoff
        assert max(prov['teacher_train_cutoffs'])+cfg['horizon']<=cutoff
        assert not prov['teacher_saw_prediction_labels']
    result=dict(status='passed',users=len(csv),saved_score_replay=True,raw_seen_filter=True,
                models=True,temporal_oof=True,source_sha256=True,smoke=r['smoke'])
    write_json(a.run/'independent_verification.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()
