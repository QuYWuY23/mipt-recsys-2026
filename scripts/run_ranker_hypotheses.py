"""Independent temporal ablations C/H1/H2/H3; no test inference or submission."""
import argparse, copy, gc, json, os, sys, time, traceback, zipfile
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'2')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
from recsys import nightly as n
from recsys.data import write_json, sha256, INPUTS, ndcg_per_user

BASE=list(n.FEATURES)
EXTRA=['sasrec_score','sasrec_rank','sasrec_gap','sasrec_als_agree','sasrec_audio_agree']

class NeuralStage(n.Stage):
    neural=None
    def features(self,rows,chosen=None):
        names=n.FEATURES
        try:
            n.FEATURES=BASE
            x=super().features(rows,chosen)
        finally:
            n.FEATURES=names
        if self.neural is None: return x
        result=[]
        for i,row in enumerate(rows):
            p=np.arange(self.cfg['k']) if chosen is None else chosen[i]
            s=np.asarray(self.neural[row]); order=np.lexsort((self.candidates[row],-s))
            ranks=np.empty(len(s),dtype=np.int32); ranks[order]=np.arange(1,len(s)+1)
            result.append(np.column_stack([s[p],ranks[p],s.max()-s[p],
                (ranks[p]<=10)&(self.ranks[row,p,0]<=100),
                (ranks[p]<=10)&(self.ranks[row,p,1]<=100)]).astype(np.float32))
        return np.column_stack([x,np.concatenate(result)])

def hard_positions(pool,truth,negatives,seed,tree,neural):
    rng=np.random.default_rng(seed); rows=[]; selected=[]
    assert negatives%4==0
    q=negatives//4
    for row in range(len(pool)):
        pos=np.flatnonzero(pool[row]==truth[row])
        if not len(pos): continue
        used={int(pos[0])}; take=[]
        for scores in [tree[row],neural[row],-np.arange(len(pool[row]))]:
            order=np.lexsort((pool[row],-np.asarray(scores)))
            added=0
            for col in order:
                if int(col) in used: continue
                used.add(int(col)); take.append(int(col)); added+=1
                if added==q: break
        rest=np.array([i for i in range(len(pool[row])) if i not in used])
        take.extend(rng.choice(rest,negatives-len(take),replace=False).tolist())
        rows.append(row); selected.append(np.sort([int(pos[0]),*take]))
    return np.asarray(rows,dtype=np.int32),selected

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=ROOT); p.add_argument('--bootstrap',type=Path)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    cfg=json.loads((ROOT/'configs/ranker_night.json').read_text()); cfg=copy.deepcopy(cfg)
    cfg['budget_seconds']=21600
    cfg['save_training_state']=True
    device='cpu' if a.smoke and not torch.cuda.is_available() else 'cuda'
    if not a.smoke and not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if a.smoke:
        cfg.update(smoke=True,smoke_history_users=96,smoke_eval_users=24,monitor_users=8,
                   negatives=16,batch_users=4,graph_neighbors=16,boost_chunk=2,budget_seconds=1800)
        cfg['sasrec'].update(dimension=16,max_length=16,blocks=1,batch_size=4,max_epochs=1)
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); deadline=started+cfg['budget_seconds']
    report=dict(status='running',device=device,smoke=a.smoke,results={},failures=[],k=4000,
                source_seed=42,student_seeds=[42,43],new_confirmation_cutoff=13856400,confirmation_independent=False,
                kaggle_submitted=False,elapsed_seconds=0)
    write_json(a.out/'config.json',cfg)
    assert {f:sha256(a.data/f) for f in INPUTS}==cfg['data_sha256']
    # Confirm availability before outcomes are opened. This cutoff is disjoint
    # from the earlier confirm horizon and was absent from the existing registry.
    maximum=int(pd.read_csv(a.data/'train.csv',usecols=['timestamp']).timestamp.max())
    assert maximum>=cfg['confirm_cutoff']+cfg['horizon']
    write_json(a.out/'plan.json',dict(arms=['C','H1','H2','H3'],seeds=[42,43],
        train_cutoffs=cfg['train_cutoffs'],early=cfg['tune_cutoff'],confirm=cfg['confirm_cutoff'],confirmation_independent=False,
        fixed_epochs=1 if a.smoke else 14,trees=[4,8] if a.smoke else [1600,3200],
        confirmation_selection='one early winner positive on both seeds; otherwise C',
        maximum_train_timestamp=maximum,created_moscow=n.now(),budget_seconds=cfg['budget_seconds']))
    def save():
        report['elapsed_seconds']=time.monotonic()-started; write_json(a.out/'summary.json',report)
    def stage(c):
        return NeuralStage(a.data,a.out,cfg,c,a.bootstrap).fit_sources(deadline).prepare_candidates(deadline)
    def neural(s):
        d=a.out/'neural'/str(s.cutoff); path=d/'scores.npy'
        if not path.exists():
            model,_=n.train_sequence('sasrec_id',s,cfg,device,d,deadline,fixed_epochs=1 if a.smoke else 14)
            n.sequence_scores(s,model,device,path,deadline=deadline); del model
            write_json(d/'provenance.json',dict(history_max=s.history.now,cutoff=s.cutoff,labels_used=False))
        return np.load(path,mmap_mode='r')
    def matrix(stages,path,arm):
        sampler=n.sampled_positions
        try:
            n.FEATURES=BASE+EXTRA if arm=='H2' else BASE
            lookup={}
            if arm=='H3':
                for s in stages:
                    lookup[id(s.candidates)]=(teacher(s),neural(s))
                n.sampled_positions=lambda pool,truth,neg,seed: hard_positions(pool,truth,neg,seed,*lookup[id(pool)])
            for s in stages: s.neural=neural(s) if arm=='H2' else None
            n.prepare_training(stages,path,cfg,deadline)
        finally:
            n.sampled_positions=sampler
            for s in stages: s.neural=None
            n.FEATURES=BASE
    def teacher(s):
        d=a.out/'teachers'/str(s.cutoff); path=d/'scores.npy'
        if not path.exists():
            folds=[s.cutoff-2*cfg['horizon'],s.cutoff-cfg['horizon']]
            prior=[stage(c) for c in folds]
            train=d/'training'; matrix(prior,train,'C')
            del prior; gc.collect()
            model,_=n.train_boost('catboost_d6',train,s,cfg,device,d,deadline,fixed_trees=4 if a.smoke else 1600)
            n.score_boost(s,model,'catboost_d6',device,path,deadline=deadline); del model
            write_json(d/'provenance.json',dict(train_cutoffs=folds,label_max=folds[-1]+cfg['horizon'],prediction_cutoff=s.cutoff))
            assert folds[-1]+cfg['horizon']<=s.cutoff
            clean(train)
        return np.load(path,mmap_mode='r')
    def clean(path):
        # Delete only the three reproducible matrices in this owned output directory.
        for name in ['x.npy','y.npy','groups.npy']:
            target=(path/name).resolve(); assert target.is_relative_to(a.out.resolve())
            if target.exists(): target.unlink()
    def fit_eval(arm,seed,train,s,phase):
        n.check_time(deadline)
        n.FEATURES=BASE+EXTRA if arm=='H2' else BASE
        s.neural=neural(s) if arm=='H2' else None
        local=copy.deepcopy(cfg); local['seed']=seed
        count=(8 if arm=='H1' else 4) if a.smoke else (3200 if arm=='H1' else 1600)
        d=a.out/phase/arm/str(seed)
        model,_=n.train_boost('catboost_d6',train,s,local,device,d,deadline,fixed_trees=count)
        scores=n.score_boost(s,model,'catboost_d6',device,d/'scores.npy',deadline=deadline)
        pred=n.top_predictions(s,scores); vals=ndcg_per_user(pred,s.truth)
        np.savez_compressed(d/'predictions.npz',user_ids=s.users,truth=s.catalog.ids[s.truth],predictions=s.catalog.ids[pred],values=vals)
        info=dict(arm=arm,seed=seed,trees=count,**n.score_metrics(s,scores))
        write_json(d/'result.json',info); print('HYPOTHESIS RESULT',phase,info,flush=True)
        report['results'].setdefault(phase,{}).setdefault(arm,{})[str(seed)]=info
        s.neural=None; n.FEATURES=BASE; del model,scores; gc.collect()
        if device=='cuda': torch.cuda.empty_cache()
        save(); return vals
    try:
        # Matrix C is reused by C and H1; all teacher outputs are time-OOF.
        stages=[stage(c) for c in cfg['train_cutoffs']]
        tune=stage(cfg['tune_cutoff']); early={}
        for arm in ['C','H1','H2','H3']:
            train=a.out/('training_C' if arm in ['C','H1'] else 'training_'+arm)
            if arm!='H1': matrix(stages,train,arm)
            early[arm]=[fit_eval(arm,seed,train,tune,'early') for seed in [42,43]]
            if arm=='H1': clean(a.out/'training_C')
            elif arm not in ['C']: clean(train)
        eligible=[arm for arm in ['H1','H2','H3'] if all((v-b).mean()>0 for v,b in zip(early[arm],early['C']))]
        winner=max(eligible,key=lambda arm:np.mean(early[arm])) if eligible else 'C'
        write_json(a.out/'frozen_selection.json',dict(winner=winner,cutoff=cfg['tune_cutoff'],confirmation_used=False,created_moscow=n.now()))
        del stages,tune; gc.collect()
        # Refit with all completed label windows, ending at the new cutoff.
        cuts=[*cfg['train_cutoffs'],cfg['tune_cutoff']]
        stages=[stage(c) for c in cuts]; confirm=stage(cfg['confirm_cutoff']); late={}
        for arm in dict.fromkeys(['C',winner]):
            train=a.out/('training_'+arm+'_confirm')
            matrix(stages,train,arm)
            late[arm]=[fit_eval(arm,seed,train,confirm,'confirm') for seed in [42,43]]
            clean(train)
        if winner!='C':
            delta=np.mean(late[winner],axis=0)-np.mean(late['C'],axis=0)
            rng=np.random.default_rng(20261205)
            boot=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(10000)])
            report['confirmation']=dict(winner=winner,mean_delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                both_seeds_positive=all((v-b).mean()>0 for v,b in zip(late[winner],late['C'])),
                uncertainty_note='User bootstrap conditional on two fitted seeds; does not cover all training variability')
        report['status']='smoke_completed' if a.smoke else 'completed'; save()
    except BaseException:
        report['status']='failed'; report['failures'].append(traceback.format_exc()); save(); raise
    finally:
        n.FEATURES=BASE
        files=[Path(__file__),ROOT/'src/recsys/nightly.py',ROOT/'configs/ranker_night.json']
        with zipfile.ZipFile(a.out/'code_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in files: z.write(f,f.relative_to(ROOT))
        write_json(a.out/'code_sha256.json',{str(f.relative_to(ROOT)):sha256(f) for f in files})

if __name__=='__main__': main()
