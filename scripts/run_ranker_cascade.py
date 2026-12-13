"""Bounded GPU comparison: H1+H2 and natural, temporal OOF shortlists.

No test inference, submission, target insertion, or sampled-negative evaluation.
The upstream selector has seed42 throughout the stage3 pilot; only the final
stage's seed is varied if this pilot is subsequently expanded.
"""
import argparse, copy, gc, json, os, shutil, sys, time, traceback, zipfile, threading, subprocess
from pathlib import Path
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import torch
from recsys import nightly as n
from recsys.data import INPUTS, sha256, write_json
from recsys.cascade import (TREE_FEATURES, teacher_features, shortlist_positions,
                            natural_training_selection, finite_pool_metrics, paired_bootstrap)
from run_ranker_hypotheses import BASE, EXTRA, NeuralStage


class CascadeStage(NeuralStage):
    teacher = None
    per_source = 100

    def features(self, rows, chosen=None):
        x = super().features(rows, chosen)
        if self.teacher is None: return x
        extra = []
        for i, row in enumerate(rows):
            pos = np.arange(self.cfg['k']) if chosen is None else chosen[i]
            extra.append(teacher_features(self.candidates[row], self.teacher[row],
                                          self.neural[row], pos, self.per_source))
        return np.column_stack([x, np.concatenate(extra)])


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT)
    p.add_argument('--bootstrap', type=Path)
    p.add_argument('--reuse', type=Path, help='Pinned outputs of hypotheses v2')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--replicate-stage3-seed', type=int)
    p.add_argument('--cascade-reuse', type=Path)
    p.add_argument('--replication-manifest', type=Path)
    a = p.parse_args()
    if a.replication_manifest: a.replication_manifest = a.replication_manifest.resolve()
    cfg = read(ROOT / 'configs/ranker_night.json')
    plan = read(ROOT / 'configs/ranker_cascade.json')
    cfg.update(save_training_state=True, budget_seconds=plan['budget_seconds'])
    replica = a.replicate_stage3_seed is not None
    if replica:
        assert a.replicate_stage3_seed != 42 and a.cascade_reuse and a.replication_manifest and a.reuse
        cfg = read(a.cascade_reuse / 'config.json')
        assert cfg['seed'] == 42, 'Keep upstream seed fixed'
        cfg.update(save_training_state=True, budget_seconds=10800)
        pins = read(a.replication_manifest)
        plan = dict(plan, stage3_seed=a.replicate_stage3_seed, per_source_sizes=[pins['per_source']],
                    experiment='fixed-selector final-stage seed replication')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not a.smoke and device != 'cuda': raise RuntimeError('Full experiment requires CUDA')
    if a.smoke:
        cfg.update(smoke=True, smoke_history_users=96, smoke_eval_users=24, monitor_users=8,
                   negatives=16, batch_users=4, graph_neighbors=16, boost_chunk=2, budget_seconds=2400)
        cfg['sasrec'].update(dimension=16, max_length=16, blocks=1, batch_size=4, max_epochs=1)
        if not replica: a.reuse = None
    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); deadline = started + cfg['budget_seconds']
    resource_stop = threading.Event()
    resource_log = dict(sample_interval_seconds=2, sampled_peak_rss_bytes=0,
                        sampled_peak_gpu_memory_mib=[], note='GPU usage is device-wide; samples may miss short peaks')
    def monitor_resources():
        import psutil
        process=psutil.Process()
        count=0
        while not resource_stop.is_set():
            resource_log['sampled_peak_rss_bytes']=max(resource_log['sampled_peak_rss_bytes'],process.memory_info().rss)
            if count%8==0:
                try:
                    result=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
                    current=[int(line) for line in result.stdout.splitlines()]
                    old=resource_log['sampled_peak_gpu_memory_mib'] or [0]*len(current)
                    resource_log['sampled_peak_gpu_memory_mib']=[max(x,y) for x,y in zip(old,current)]
                except (OSError,ValueError,subprocess.TimeoutExpired): pass
                write_json(a.out/'resource_usage.json',resource_log)
            count+=1
            resource_stop.wait(2)
    resource_thread=threading.Thread(target=monitor_resources,daemon=True);resource_thread.start()
    trees = 8 if a.smoke else 3200
    report = dict(status='running', device=device, smoke=a.smoke, results={}, comparisons={},
        failures=[], k=4000, seed_list=[42,43], stage3_seed=a.replicate_stage3_seed if replica else 42, selector_seed=42,
        confirmation_independent=False, kaggle_submitted=False, reused_files={})
    write_json(a.out / 'config.json', cfg); write_json(a.out / 'plan.json', plan)
    frozen_seen = {}

    def frozen(label, name):
        root = a.cascade_reuse if label == 'cascade' else a.reuse
        key = label + '/' + name
        path = root / name
        assert path.resolve().is_relative_to(root.resolve())
        if key not in frozen_seen:
            value = sha256(path)
            assert value == pins['files'][key], key
            frozen_seen[key] = value
            report['reused_files'][key] = value
        return path

    def selector(phase, arm):
        name = f'{phase}/{arm}/42/scores.npy'
        label = 'cascade' if 'cascade/' + name in pins['files'] else 'hypotheses'
        return np.load(frozen(label, name), mmap_mode='r')

    def save():
        report['elapsed_seconds'] = time.monotonic() - started
        import psutil
        report['observed_rss_max_bytes'] = max(report.get('observed_rss_max_bytes', 0), psutil.Process().memory_info().rss)
        write_json(a.out / 'summary.json', report)

    def reused(path):
        relative = str(path.relative_to(a.reuse).as_posix())
        digest = sha256(path)
        expected = read(ROOT / 'configs/cascade_reuse_manifest.json')['files'].get(relative)
        if expected is not None: assert digest == expected, relative
        report['reused_files'][relative] = digest
        return path

    def stage(cutoff):
        cached = a.out / 'cache' / str(cutoff)
        prior_root = a.cascade_reuse if replica else a.reuse
        prior = prior_root / 'cache' / str(cutoff) if prior_root else None
        bootstrap = a.bootstrap
        if prior and (prior / 'als.npz').exists(): bootstrap = prior_root / 'cache'
        s = CascadeStage(a.data, a.out, cfg, cutoff, bootstrap)
        if replica and prior and (prior / 'als.npz').exists(): s.bootstrap = prior
        if prior and (prior / 'ready.json').exists() and not (cached / 'ready.json').exists():
            meta = read(prior / 'ready.json')
            assert meta['cutoff'] == cutoff and meta['k'] == 4000 and meta['max_history_timestamp'] <= cutoff
            for name in ['users.npy','catalog.npy','truth.npy']:
                np.testing.assert_array_equal(np.load(cached / name), np.load(prior / name))
            for name in ['candidates.npy','ranks.npy']:
                if os.name == 'nt':
                    os.link((prior / name).resolve(), cached / name)
                else:
                    os.symlink((prior / name).resolve(), cached / name)
            write_json(cached / 'ready.json', {**meta, 'reused_from':str(prior)})
        return s.fit_sources(deadline).prepare_candidates(deadline)

    neural_cache = {}
    def neural(s):
        if s.cutoff in neural_cache: return neural_cache[s.cutoff]
        if replica:
            name = f'neural/{s.cutoff}/scores.npy'
            label = 'cascade' if 'cascade/' + name in pins['files'] else 'hypotheses'
            frozen(label, f'neural/{s.cutoff}/provenance.json')
            neural_cache[s.cutoff] = np.load(frozen(label, name), mmap_mode='r')
            assert neural_cache[s.cutoff].shape == s.candidates.shape
            return neural_cache[s.cutoff]
        d = a.out / 'neural' / str(s.cutoff); path = d / 'scores.npy'
        if a.reuse and (a.reuse / 'neural' / str(s.cutoff) / 'scores.npy').exists():
            origin = a.reuse / 'neural' / str(s.cutoff)
            provenance = read(reused(origin / 'provenance.json'))
            assert provenance['cutoff'] == s.cutoff and provenance['history_max'] <= s.cutoff and not provenance['labels_used']
            model_info = torch.load(reused(origin / 'best.pt'), map_location='cpu', weights_only=True)
            assert model_info['training_cutoff'] == s.cutoff and model_info['epoch'] == 14
            assert model_info['data_sha256'] == cfg['data_sha256']
            np.testing.assert_array_equal(model_info['item_ids'], s.catalog.ids)
            del model_info
            scores = np.load(reused(origin / 'scores.npy'), mmap_mode='r')
            assert scores.shape == s.candidates.shape
            neural_cache[s.cutoff] = scores
            return scores
        if not path.exists():
            model, _ = n.train_sequence('sasrec_id', s, cfg, device, d, deadline, fixed_epochs=1 if a.smoke else 14)
            n.sequence_scores(s, model, device, path, deadline=deadline)
            del model; gc.collect()
            write_json(d / 'provenance.json', dict(cutoff=s.cutoff, history_max=s.history.now,
                labels_used=False, fixed_epochs=1 if a.smoke else 14))
        neural_cache[s.cutoff] = np.load(path, mmap_mode='r')
        return neural_cache[s.cutoff]

    def set_mode(s, arm, tree=None, size=100):
        s.neural = neural(s) if arm in ['H12','R'] else None
        s.teacher = tree if arm == 'R' else None
        s.per_source = size
        n.FEATURES = BASE + (EXTRA if arm in ['H12','R'] else []) + (TREE_FEATURES if arm == 'R' else [])

    def reset(stages):
        for s in stages: s.neural = s.teacher = None
        n.FEATURES = BASE

    def clean(path):
        for name in ['x.npy','y.npy','groups.npy']:
            target = (path / name).resolve()
            assert target.is_relative_to(a.out.resolve())
            if target.exists(): target.unlink()

    def matrix(stages, path, arm):
        if (path / 'ready.json').exists(): return
        for s in stages: set_mode(s, arm)
        n.prepare_training(stages, path, cfg, deadline)
        reset(stages)

    def record(phase, arm, seed, s, scores, directory, seconds, extra=None):
        pred, vals = finite_pool_metrics(s.candidates, s.truth, scores)
        np.savez_compressed(directory / 'predictions.npz', user_ids=s.users,
            truth=s.catalog.ids[s.truth], predictions=s.catalog.ids[pred], values=vals)
        history_length = np.array([s.history.ptr[p+1]-s.history.ptr[p] for p in s.positions])
        frame = pd.DataFrame(dict(user_id=s.users, value=vals, hit=vals>0, history_length=history_length,
                                  target_popularity=s.history.popularity[s.truth]))
        frame['history_bucket'] = pd.cut(frame.history_length,[0,10,30,100,np.inf],labels=['2-10','11-30','31-100','101+']).astype(str)
        frame['popularity_bucket'] = pd.cut(frame.target_popularity,[-1,0,10,100,np.inf],labels=['cold','1-10','11-100','101+']).astype(str)
        segments = {}
        for col in ['history_bucket','popularity_bucket']:
            segments[col] = {str(k):dict(users=len(g),ndcg10=float(g.value.mean()),hitrate10=float(g.hit.mean())) for k,g in frame.groupby(col)}
        info = dict(arm=arm, seed=seed, ndcg10=float(vals.mean()), hitrate10=float((vals>0).mean()),
            users=len(vals), seconds=seconds, segments=segments, **(extra or {}))
        write_json(directory / 'result.json', info)
        report['results'].setdefault(phase,{}).setdefault(arm,{})[str(seed)] = info
        print('CASCADE RESULT', phase, arm, seed, {k:info[k] for k in ['ndcg10','hitrate10','seconds']}, flush=True)
        save(); return vals

    def fit_eval(stages, s, phase, arm, seed):
        d = a.out / phase / arm / str(seed); d.mkdir(parents=True,exist_ok=True)
        if arm == 'H1' and a.reuse:
            source = a.reuse / phase / 'H1' / str(seed)
            pred = np.load(reused(source / 'predictions.npz'))
            np.testing.assert_array_equal(pred['user_ids'], s.users)
            np.testing.assert_array_equal(pred['truth'], s.catalog.ids[s.truth])
            scores = np.load(reused(source / 'scores.npy'), mmap_mode='r')
            prior = read(reused(source / 'result.json'))
            vals = record(phase, arm, seed, s, scores, d, 0, dict(reused=True, original_result=prior, source=str(source)))
            np.testing.assert_allclose(vals, pred['values'], rtol=0, atol=1e-12)
            return vals, scores
        path = a.out / ('training_' + phase + '_' + arm)
        matrix(stages, path, arm); set_mode(s, arm)
        local = copy.deepcopy(cfg); local['seed'] = seed
        began = time.monotonic()
        model, _ = n.train_boost('catboost_d6', path, s, local, device, d, deadline, fixed_trees=trees)
        fit_seconds = time.monotonic() - began
        scores = n.score_boost(s, model, 'catboost_d6', device, d / 'scores.npy', deadline=deadline)
        vals = record(phase,arm,seed,s,scores,d,time.monotonic()-began,
                      dict(fit_seconds=fit_seconds,inference_seconds=time.monotonic()-began-fit_seconds,trees=trees))
        reset([s]); del model; gc.collect()
        return vals, scores

    teacher_cache = {}
    def teacher(s, arm):
        key = (s.cutoff,arm)
        if key in teacher_cache: return teacher_cache[key]
        if replica:
            if s.cutoff == cfg['tune_cutoff']:
                result = selector('early', arm)
            else:
                provenance = read(frozen('cascade', f'teachers/{arm}/{s.cutoff}/provenance.json'))
                assert provenance['label_max'] <= s.cutoff and not provenance['teacher_saw_prediction_labels']
                result = np.load(frozen('cascade', f'teachers/{arm}/{s.cutoff}/scores.npy'), mmap_mode='r')
            assert result.shape == s.candidates.shape
            teacher_cache[key] = result
            return result
        d = a.out / 'teachers' / arm / str(s.cutoff); path = d / 'scores.npy'
        if not path.exists():
            cuts = [s.cutoff-2*cfg['horizon'],s.cutoff-cfg['horizon']]
            assert cuts[-1] + cfg['horizon'] <= s.cutoff
            prior = [stage(c) for c in cuts]
            train = d / 'training'; matrix(prior,train,arm)
            del prior; gc.collect()
            set_mode(s,arm)
            model,_ = n.train_boost('catboost_d6',train,s,cfg,device,d,deadline,fixed_trees=trees)
            n.score_boost(s,model,'catboost_d6',device,path,deadline=deadline)
            reset([s]); del model; gc.collect(); clean(train)
            write_json(d / 'provenance.json',dict(arm=arm,seed=42,trees=trees,train_cutoffs=cuts,
                label_max=cuts[-1]+cfg['horizon'],prediction_cutoff=s.cutoff,teacher_saw_prediction_labels=False))
        teacher_cache[key] = np.load(path,mmap_mode='r')
        return teacher_cache[key]

    def short_training(stages, arm, size, path):
        if (path / 'ready.json').exists(): return
        path.mkdir(parents=True,exist_ok=True)
        selections, folds = [], []
        for s in stages:
            ts, ns = teacher(s,arm), neural(s)
            if replica:
                original = np.load(frozen('cascade', f'{path.name}/selection_{s.cutoff}.npz'))
                positions = original['positions']
                np.testing.assert_array_equal(original['user_ids'], s.users)
            else:
                positions = shortlist_positions(s.candidates,ts,ns,size)
            rows,chosen = natural_training_selection(s.candidates,s.truth,positions)
            if replica: np.testing.assert_array_equal(rows, original['retained_rows'])
            selections.append((rows,chosen))
            np.savez_compressed(path / f'selection_{s.cutoff}.npz',positions=positions,retained_rows=rows,user_ids=s.users)
            folds.append(dict(cutoff=s.cutoff,label_max_timestamp=s.cutoff+cfg['horizon'],
                groups=len(rows),missed_groups=len(s.users)-len(rows),target_insertion=False,
                mean_size=float((positions>=0).sum(axis=1).mean()),teacher_label_max=s.cutoff))
        groups = np.array([len(p) for _, selected in selections for p in selected],dtype=np.int32)
        if not len(groups): raise ValueError('No naturally retained positives')
        names = BASE+EXTRA+TREE_FEATURES
        x = np.lib.format.open_memmap(path/'x.npy',mode='w+',dtype=np.float32,shape=(int(groups.sum()),len(names)))
        y = np.lib.format.open_memmap(path/'y.npy',mode='w+',dtype=np.int32,shape=(len(x),))
        cursor=0
        for s,(rows,chosen) in zip(stages,selections):
            set_mode(s,'R',teacher(s,arm),size)
            for start in range(0,len(rows),cfg['batch_users']):
                n.check_time(deadline)
                batch=rows[start:start+cfg['batch_users']]; selected=chosen[start:start+cfg['batch_users']]
                block=s.features(batch,selected)
                labels=np.concatenate([(s.candidates[row,pos]==s.truth[row]).astype(np.int32) for row,pos in zip(batch,selected)])
                assert np.isfinite(block).all()
                x[cursor:cursor+len(block)]=block; y[cursor:cursor+len(block)]=labels; cursor+=len(block)
            print('CASCADE TRAIN FEATURES',s.cutoff,size,len(rows),flush=True)
        assert cursor==len(x)
        x.flush(); y.flush(); np.save(path/'groups.npy',groups)
        write_json(path/'ready.json',dict(rows=len(x),groups=len(groups),features=names,folds=folds,
            negative_sampling='all natural union shortlist candidates; no target insertion',per_source=size,
            selector_arm=arm,selector_seed=42))
        if replica:
            expected = read(frozen('cascade', path.name + '/ready.json'))
            actual = read(path / 'ready.json')
            assert actual == expected, 'Training groups, ordering or feature specification changed'
            write_json(path / 'matrix_sha256.json', {name: sha256(path / name) for name in ['x.npy','y.npy','groups.npy']})
        reset(stages)

    def short_eval(stages,s,phase,source_arm,source_scores,size,fit=True):
        ts, ns = source_scores, neural(s)
        final_seed = a.replicate_stage3_seed if replica else 42
        if replica:
            positions = np.load(frozen('cascade', f'{phase}/R{size}/42/positions.npy'))
        else:
            positions = shortlist_positions(s.candidates,ts,ns,size)
        d=a.out/phase/f'R{size}'/str(final_seed); d.mkdir(parents=True,exist_ok=True)
        np.save(d/'positions.npy',positions)
        retained = np.array([np.any(s.candidates[row,p[p>=0]]==s.truth[row]) for row,p in enumerate(positions)])
        # A filter-only control, with exactly the same selected candidates.
        filtered = np.full(s.candidates.shape,-np.inf,dtype=np.float32)
        for row,p in enumerate(positions):
            p=p[p>=0]; filtered[row,p]=ts[row,p]
        _, control = finite_pool_metrics(s.candidates,s.truth,filtered)
        np.savez_compressed(d/'filter_control.npz',values=control,user_ids=s.users)
        np.savez_compressed(d/'coverage.npz',retained=retained,user_ids=s.users)
        del filtered
        train=a.out/f'training_R{size}_{phase}'
        short_training(stages,source_arm,size,train)
        set_mode(s,'R',ts,size)
        began=time.monotonic()
        local = copy.deepcopy(cfg)
        local['seed'] = final_seed
        model,_=n.train_boost('catboost_d6',train,s,local,device,d,deadline,fixed_trees=trees)
        fit_seconds=time.monotonic()-began
        short_scores=np.full(positions.shape,-np.inf,dtype=np.float32)
        full_scores=np.full(s.candidates.shape,-np.inf,dtype=np.float32)
        if replica:
            from catboost import CatBoostRanker
            previous = CatBoostRanker()
            previous.load_model(str(frozen('cascade', f'{phase}/R{size}/42/best.cbm')))
            old_scores = np.load(frozen('cascade', f'{phase}/R{size}/42/short_scores.npy'), mmap_mode='r')
        for start in range(0,len(s.users),cfg['batch_users']):
            n.check_time(deadline)
            rows=np.arange(start,min(start+cfg['batch_users'],len(s.users)))
            chosen=[positions[row][positions[row]>=0] for row in rows]
            block=s.features(rows,chosen)
            pred=n.boost_predict(model,'catboost_d6',block,device,cfg['threads'])
            if replica:
                replay = n.boost_predict(previous,'catboost_d6',block,device,cfg['threads'])
            cursor=0
            for row,p in zip(rows,chosen):
                if replica:
                    np.testing.assert_array_equal(np.asarray(replay[cursor:cursor+len(p)],dtype=np.float32), old_scores[row,:len(p)])
                short_scores[row,:len(p)]=pred[cursor:cursor+len(p)]
                full_scores[row,p]=pred[cursor:cursor+len(p)]; cursor+=len(p)
        np.save(d/'short_scores.npy',short_scores)
        vals=record(phase,f'R{size}',final_seed,s,full_scores,d,time.monotonic()-began,
            dict(fit_seconds=fit_seconds,inference_seconds=time.monotonic()-began-fit_seconds,
                 trees=trees,per_source=size,mean_size=float((positions>=0).sum(axis=1).mean()),
                 target_coverage=float(retained.mean()),lost_groups=int((~retained).sum()),
                 filter_control_ndcg10=float(control.mean()),selector_arm=source_arm,selector_seed=42,
                 baseline_feature_replay_verified=replica))
        np.testing.assert_array_equal(vals[~retained],np.zeros((~retained).sum()))
        reset([s]); del model,full_scores; gc.collect(); clean(train)
        return vals

    try:
        assert {f:sha256(a.data/f) for f in INPUTS}==cfg['data_sha256']
        if replica:
            from cascade_replication import validate_feature_code
            for name in ['config.json','summary.json','code_sha256.json','code_snapshot.zip',
                         'frozen_main_selection.json','frozen_cascade_selection.json']:
                frozen('cascade', name)
            validate_feature_code(a.cascade_reuse)
            original = read(a.cascade_reuse / 'summary.json')
            assert original['status'] == ('smoke_completed' if a.smoke else 'completed') and not original['failures']
            source_arm, size = original['selected_main_arm'], original['stage3_finalist']
            assert source_arm == pins['source_arm'] and size == pins['per_source']
            if not a.smoke: assert size == 200 and source_arm == 'H1'
            report.update(replication=True, selected_main_arm=source_arm, stage3_finalist=size,
                          selector_seed=42, changed_factor='final CatBoost seed only', baseline_final_seed=42)
            for phase, cutoff in [('early', cfg['tune_cutoff']), ('confirm', cfg['confirm_cutoff'])]:
                cuts = cfg['train_cutoffs'] + ([cfg['tune_cutoff']] if phase == 'confirm' else [])
                stages = [stage(c) for c in cuts]
                evaluation = stage(cutoff)
                vals = short_eval(stages, evaluation, phase, source_arm, selector(phase,source_arm), size)
                previous = np.load(frozen('cascade', f'{phase}/R{size}/42/predictions.npz'))
                previous_info = read(frozen('cascade', f'{phase}/R{size}/42/result.json'))
                assert abs(previous['values'].mean()-previous_info['ndcg10']) < 1e-12
                np.testing.assert_array_equal(previous['user_ids'], evaluation.users)
                np.testing.assert_array_equal(previous['truth'], evaluation.catalog.ids[evaluation.truth])
                name = f'{phase}/{source_arm}/42/predictions.npz'
                label = 'cascade' if 'cascade/' + name in pins['files'] else 'hypotheses'
                control = np.load(frozen(label, name))
                np.testing.assert_array_equal(control['user_ids'], evaluation.users)
                np.testing.assert_array_equal(control['truth'], previous['truth'])
                np.testing.assert_array_equal(control['values'], np.load(a.out/phase/f'R{size}'/str(a.replicate_stage3_seed)/'filter_control.npz')['values'])
                report['comparisons'][phase+'_seed43_vs_seed42'] = paired_bootstrap(vals,previous['values'],repetitions=200 if a.smoke else 10000)
                report['comparisons'][phase+'_vs_fixed_selector42'] = paired_bootstrap(vals,np.load(a.out/phase/f'R{size}'/str(a.replicate_stage3_seed)/'filter_control.npz')['values'],repetitions=200 if a.smoke else 10000)
                reset(stages+[evaluation]);del stages,evaluation;gc.collect()
                clean(a.out/f'training_R{size}_{phase}')
                save()
            assert set(pins['files']) == set(frozen_seen), 'Unused frozen input or incomplete replication'
            report['status'] = 'smoke_completed' if a.smoke else 'completed';save()
            return
        if a.reuse:
            source_cfg=read(reused(a.reuse/'config.json'))
            source_report=read(reused(a.reuse/'summary.json'))
            assert source_cfg['data_sha256']==cfg['data_sha256'] and source_report['status']=='completed'
            assert source_cfg['train_cutoffs']==cfg['train_cutoffs']
            assert read(reused(a.reuse/'code_sha256.json'))['src/recsys/nightly.py']==sha256(ROOT/'src/recsys/nightly.py')
        stages=[stage(c) for c in cfg['train_cutoffs']]; tune=stage(cfg['tune_cutoff'])
        early={}; early_scores={}
        for arm in ['H1','H12']:
            results=[fit_eval(stages,tune,'early',arm,seed) for seed in [42,43]]
            early[arm]=[x[0] for x in results]; early_scores[arm]=results[0][1]
            clean(a.out/('training_early_'+arm))
        delta=np.mean(early['H12'],axis=0)-np.mean(early['H1'],axis=0)
        report['comparisons']['early_H12_vs_H1']=paired_bootstrap(np.mean(early['H12'],axis=0),np.mean(early['H1'],axis=0),repetitions=200 if a.smoke else 10000)
        source_arm='H12' if all((x-b).mean()>0 for x,b in zip(early['H12'],early['H1'])) else 'H1'
        if a.smoke: source_arm='H12'  # Exercise nested neural OOF, regardless of tiny-cohort quality.
        sizes=plan['per_source_sizes']
        write_json(a.out/'frozen_main_selection.json',dict(arm=source_arm,confirmation_used=False,
            rule='H12 only if early delta is positive on both seeds; otherwise H1',created_moscow=n.now()))
        stage3={size:short_eval(stages,tune,'early',source_arm,early_scores[source_arm],size) for size in sizes}
        # A bounded pilot: one seed, two preselected sizes, fixed architecture.
        eligible=[size for size in sizes if (stage3[size]-early[source_arm][0]).mean()>0]
        finalist=max(eligible,key=lambda size:stage3[size].mean()) if eligible else None
        if a.smoke: finalist=sizes[0]  # Exercise late stage3 without using smoke metrics for selection.
        write_json(a.out/'frozen_cascade_selection.json',dict(per_source=finalist,source_arm=source_arm,
            confirmation_used=False,stage3_seed=42,created_moscow=n.now(),
            rule='largest early full-cohort NDCG among positive stage3 pilots; otherwise no finalist'))
        reset(stages+[tune]); del stages,tune,early_scores; gc.collect()
        cuts=[*cfg['train_cutoffs'],cfg['tune_cutoff']]
        stages=[stage(c) for c in cuts]; confirm=stage(cfg['confirm_cutoff']); late={}; late_scores={}
        for arm in ['H1','H12']:
            results=[fit_eval(stages,confirm,'confirm',arm,seed) for seed in [42,43]]
            late[arm]=[x[0] for x in results]; late_scores[arm]=results[0][1]
            clean(a.out/('training_confirm_'+arm))
        comp=paired_bootstrap(np.mean(late['H12'],axis=0),np.mean(late['H1'],axis=0),repetitions=200 if a.smoke else 10000)
        comp['both_seeds_positive']=all((x-b).mean()>0 for x,b in zip(late['H12'],late['H1']))
        comp['early_both_positive']=source_arm=='H12'
        comp['meets_planned_rule']=comp['early_both_positive'] and comp['both_seeds_positive'] and comp['ci95'][0]>0
        report['comparisons']['confirm_H12_vs_H1']=comp; save()
        if finalist is not None:
            # The exact selected main model's early scores are OOF for its tune
            # window and can be reused as the last training teacher.
            early_source=(a.out/'early'/source_arm/'42'/'scores.npy') if source_arm=='H12' or not a.reuse else (a.reuse/'early/H1/42/scores.npy')
            teacher_cache[(cfg['tune_cutoff'],source_arm)]=np.load(early_source,mmap_mode='r')
            vals=short_eval(stages,confirm,'confirm',source_arm,late_scores[source_arm],finalist)
            report['comparisons']['confirm_stage3_vs_source42']=paired_bootstrap(vals,late[source_arm][0],repetitions=200 if a.smoke else 10000)
            report['comparisons']['confirm_stage3_vs_source42']['pilot_only_one_seed']=True
        report['selected_main_arm']=source_arm
        report['stage3_finalist']=finalist
        report['status']='smoke_completed' if a.smoke else 'completed'; save()
    except BaseException:
        report['status']='failed'; report['failures'].append(traceback.format_exc()); save(); raise
    finally:
        resource_stop.set();resource_thread.join(timeout=8)
        write_json(a.out/'resource_usage.json',resource_log)
        n.FEATURES=BASE
        files=[Path(__file__),ROOT/'scripts/run_ranker_hypotheses.py',ROOT/'src/recsys/nightly.py',
            ROOT/'src/recsys/cascade.py',ROOT/'configs/ranker_night.json',ROOT/'configs/ranker_cascade.json',
            ROOT/'configs/cascade_reuse_manifest.json']
        if replica: files += [ROOT/'scripts/cascade_replication.py', a.replication_manifest]
        with zipfile.ZipFile(a.out/'code_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in files:z.write(f,f.relative_to(ROOT))
        write_json(a.out/'code_sha256.json',{str(f.relative_to(ROOT).as_posix()):sha256(f) for f in files})

if __name__=='__main__': main()
