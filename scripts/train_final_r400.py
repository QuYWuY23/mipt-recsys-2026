"""Final R400 refit and CSV, with temporal OOF selectors and no Kaggle writes.

Run once into a NEW output directory. CUDA is required except for --smoke.
All source files remain immutable; derived train.csv is the multiset merge.
"""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '2')
import argparse
import copy
import gc
import json
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from recsys import nightly as n
from recsys.data import (INPUTS, load_events, merge_histories, sha256,
                         top_indices, validate_submission, write_json)
from recsys.cascade import TREE_FEATURES, shortlist_positions, natural_training_selection
from run_ranker_hypotheses import BASE, EXTRA
from run_ranker_cascade import CascadeStage


def build_short_matrix(stages, path, config, deadline):
    """Use only naturally retrieved positives; every candidate is a negative/positive."""
    path.mkdir(parents=True, exist_ok=False)
    selections = []
    folds = []
    for stage in stages:
        positions = shortlist_positions(stage.candidates, stage.teacher, stage.neural, 400)
        rows, chosen = natural_training_selection(stage.candidates, stage.truth, positions)
        selections.append((rows, chosen))
        np.savez_compressed(path / f'selection_{stage.cutoff}.npz',
                            positions=positions, retained_rows=rows, user_ids=stage.users)
        folds.append(dict(cutoff=stage.cutoff, label_max=stage.cutoff + config['horizon'],
                          groups=len(rows), missed_groups=len(stage.users)-len(rows),
                          teacher_label_max=stage.cutoff, target_insertion=False))
    groups = np.array([len(cols) for _, selected in selections for cols in selected], dtype=np.int32)
    assert len(groups), 'No naturally retained training groups'
    x = np.lib.format.open_memmap(path / 'x.npy', mode='w+', dtype=np.float32,
                                 shape=(int(groups.sum()), 41))
    y = np.lib.format.open_memmap(path / 'y.npy', mode='w+', dtype=np.int32, shape=(len(x),))
    cursor = 0
    n.FEATURES = BASE + EXTRA + TREE_FEATURES
    for stage, (rows, chosen) in zip(stages, selections):
        stage.per_source = 400
        for start in range(0, len(rows), config['batch_users']):
            n.check_time(deadline)
            batch = rows[start:start+config['batch_users']]
            cols = chosen[start:start+config['batch_users']]
            block = stage.features(batch, cols)
            labels = np.concatenate([(stage.candidates[row, p] == stage.truth[row]).astype(np.int32)
                                     for row, p in zip(batch, cols)])
            assert block.shape[1] == 41 and np.isfinite(block).all()
            x[cursor:cursor+len(block)] = block
            y[cursor:cursor+len(block)] = labels
            cursor += len(block)
        print('FINAL R400 MATRIX', stage.cutoff, len(rows), flush=True)
    assert cursor == len(x)
    x.flush(); y.flush()
    np.save(path / 'groups.npy', groups)
    write_json(path / 'ready.json', dict(rows=len(x), groups=len(groups), folds=folds,
               features=n.FEATURES, per_source=400, target_insertion=False))
    del x, y


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--budget-seconds', type=int, default=10800)
    args = parser.parse_args()
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError('Full final refit requires CUDA; no automatic CPU fallback')
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic(); deadline = start + args.budget_seconds
    cfg = json.loads((ROOT / 'configs/ranker_night.json').read_text(encoding='utf-8'))
    cfg.update(save_training_state=True, budget_seconds=args.budget_seconds)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trees, epochs = (8, 1) if args.smoke else (3200, 14)
    if args.smoke:
        cfg.update(smoke=True, smoke_history_users=96, smoke_eval_users=24,
                   monitor_users=8, negatives=16, batch_users=4,
                   graph_neighbors=16, graph_block_size=16, boost_chunk=8)
        cfg['sasrec'].update(dimension=16, blocks=1, max_length=16, batch_size=4)
    torch.set_num_threads(cfg['threads'])
    report = dict(status='preparing', smoke=args.smoke, device=device, recipe='R400_seed42',
                  trees=trees, epochs=epochs, kaggle_submitted=False,
                  local_score=None, public_score=None, private_score=None,
                  started_moscow=n.now())
    def save(phase):
        report.update(status=phase, elapsed_seconds=time.monotonic()-start)
        write_json(args.out / 'summary.json', report)
        print('FINAL PHASE', phase, flush=True)
    save('preparing')
    try:
        assert shutil.disk_usage(args.out).free > (1 if args.smoke else 24)*2**30
        report['input_sha256'] = {name: sha256(args.data/name) for name in INPUTS}
        assert report['input_sha256'] == cfg['data_sha256'], 'Unexpected source dataset'
        # A derived file lets every historical fold use available test events only
        # when their timestamps are <= its cutoff; overlap is never double weighted.
        if args.resume_from:
            prior=json.loads((args.resume_from/'summary.json').read_text(encoding='utf-8'))
            old_cfg=json.loads((args.resume_from/'config.json').read_text(encoding='utf-8'))
            assert prior['input_sha256']==report['input_sha256']
            assert prior['smoke']==args.smoke and prior['device']==device
            assert prior['trees']==trees and prior['epochs']==epochs
            expected=copy.deepcopy(cfg);expected['data_sha256']=old_cfg['data_sha256']
            assert old_cfg==expected, 'Resume configuration mismatch'
            # Copy, do not hard-link mutable checkpoints or constructor outputs.
            # Existing cancelled-run artifacts remain unchanged.
            imported={}
            for name in ['cache','oof']:
                source=args.resume_from/name
                if source.exists():
                    shutil.copytree(source,args.out/name)
                    for path in (args.out/name).rglob('*'):
                        if path.is_file():imported[str(path.relative_to(args.out))]=sha256(path)
            report['resume_from']=str(args.resume_from)
            report['imported_files']=len(imported)
            write_json(args.out/'resume_manifest.json',imported)
        derived = args.out / 'derived_inputs'; derived.mkdir()
        train, test = load_events(args.data/'train.csv'), load_events(args.data/'test.csv')
        merged = merge_histories(train, test)
        report['history'] = dict(train_events=len(train), test_events=len(test),
                                merged_events=len(merged), max_timestamp=int(merged.timestamp.max()),
                                merge='max per-file event multiplicity; test tie order authoritative')
        merged[['user_id','item_id','timestamp']].to_csv(derived/'train.csv', index=False)
        for name in INPUTS[1:]:
            try: os.link((args.data/name).resolve(), derived/name)
            except OSError: shutil.copyfile(args.data/name, derived/name)
        cfg['data_sha256'] = {name: sha256(derived/name) for name in INPUTS}
        if args.resume_from:
            assert cfg['data_sha256']==old_cfg['data_sha256'], 'Derived history changed on resume'
        # Keep the validated historical windows and add all later completed windows.
        cuts = [*cfg['train_cutoffs'], cfg['tune_cutoff'], cfg['confirm_cutoff']]
        assert cuts[-1] + cfg['horizon'] <= int(merged.timestamp.max())
        while cuts[-1] + 2*cfg['horizon'] <= int(merged.timestamp.max()):
            cuts.append(cuts[-1]+cfg['horizon'])
        report['ranker_train_cutoffs'] = cuts
        report['ranker_label_max'] = cuts[-1]+cfg['horizon']
        report['ranker_tail_note'] = 'Only completed temporal label windows; upstream final fit uses every observed event'
        write_json(args.out/'config.json', cfg)
        with zipfile.ZipFile(args.out/'code_snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as z:
            files = [Path(__file__), ROOT/'scripts/run_ranker_hypotheses.py',
                     ROOT/'scripts/run_ranker_cascade.py', ROOT/'configs/ranker_night.json']
            files += list((ROOT/'src/recsys').glob('*.py'))
            for path in files: z.write(path, path.relative_to(ROOT))
        del train, test, merged; gc.collect()
        cache = {}
        def stage(cutoff):
            if cutoff not in cache:
                cache[cutoff] = CascadeStage(derived,args.out,cfg,cutoff).fit_sources(deadline).prepare_candidates(deadline)
            return cache[cutoff]
        def reset(stages):
            n.FEATURES = BASE
            for s in stages: s.teacher = s.neural = None
        def fit_h1(stages, target, folder):
            reset(stages+[target])
            if (folder/'best.cbm').exists():
                from catboost import CatBoostRanker
                model=CatBoostRanker();model.load_model(str(folder/'best.cbm'))
                checkpoint=json.loads((folder/'checkpoint.json').read_text(encoding='utf-8'))
                assert checkpoint['trees']==trees and model.tree_count_==trees
                assert model.feature_names_==BASE and model.get_all_params()['random_seed']==cfg['seed']
                print('REUSED H1', target.cutoff, trees, flush=True)
                return model
            n.prepare_training(stages, folder/'training', cfg, deadline)
            model, count = n.train_boost('catboost_d6',folder/'training',target,cfg,
                                         device,folder,deadline,fixed_trees=trees)
            assert count == trees and model.feature_names_ == BASE
            # The model and audit metadata are retained; sampled matrices can be
            # deterministically rebuilt and would otherwise accumulate per fold.
            for name in ['x.npy', 'y.npy', 'groups.npy']:
                (folder/'training'/name).unlink()
            return model
        save('temporal_oof')
        for cutoff in cuts:
            s = stage(cutoff)
            prior_cuts = [cutoff-2*cfg['horizon'],cutoff-cfg['horizon']]
            assert prior_cuts[-1]+cfg['horizon'] <= cutoff
            folder = args.out/'oof'/str(cutoff); folder.mkdir(parents=True,exist_ok=True)
            model = fit_h1([stage(c) for c in prior_cuts], s, folder/'teacher')
            n.score_boost(s,model,'catboost_d6',device,folder/'teacher_scores.npy',deadline=deadline)
            del model
            checkpoint=folder/'neural/latest.pt'
            model, count = n.train_sequence('sasrec_id',s,cfg,device,folder/'neural',deadline,
                           fixed_epochs=epochs,resume_from=checkpoint if checkpoint.exists() else None)
            assert count == epochs
            n.sequence_scores(s,model,device,folder/'neural_scores.npy',deadline=deadline)
            del model; gc.collect()
            if device == 'cuda': torch.cuda.empty_cache()
            write_json(folder/'provenance.json',dict(prediction_cutoff=cutoff,
                       teacher_train_cutoffs=prior_cuts,teacher_label_max=cutoff,
                       neural_history_max=s.history.now,teacher_saw_prediction_labels=False))
            report['last_completed_oof']=cutoff
            save('temporal_oof')
        # The final selector is refitted on all admitted, completed label windows.
        stages = [stage(c) for c in cuts]
        save('final_h1_fit')
        final = CascadeStage(derived,args.out,cfg,None,final=True).fit_sources(deadline).prepare_candidates(deadline)
        h1 = fit_h1(stages,final,args.out/'final/H1')
        n.score_boost(final,h1,'catboost_d6',device,args.out/'final/h1_scores.npy',deadline=deadline)
        del h1
        save('final_sasrec_fit')
        neural, count = n.train_sequence('sasrec_id',final,cfg,device,args.out/'final/neural',deadline,fixed_epochs=epochs)
        assert count == epochs
        n.sequence_scores(final,neural,device,args.out/'final/neural_scores.npy',deadline=deadline)
        del neural; gc.collect()
        for s in stages:
            folder=args.out/'oof'/str(s.cutoff)
            s.teacher=np.load(folder/'teacher_scores.npy',mmap_mode='r')
            s.neural=np.load(folder/'neural_scores.npy',mmap_mode='r')
        save('final_r400_fit')
        matrix=args.out/'training_R400'
        build_short_matrix(stages,matrix,cfg,deadline)
        reset(stages)
        final.teacher=np.load(args.out/'final/h1_scores.npy',mmap_mode='r')
        final.neural=np.load(args.out/'final/neural_scores.npy',mmap_mode='r')
        final.per_source=400; n.FEATURES=BASE+EXTRA+TREE_FEATURES
        model,count=n.train_boost('catboost_d6',matrix,final,cfg,device,
                                  args.out/'final/R400',deadline,fixed_trees=trees)
        assert count==trees and model.feature_names_==n.FEATURES
        save('inference')
        positions=shortlist_positions(final.candidates,final.teacher,final.neural,400)
        np.save(args.out/'final/positions.npy',positions)
        short_scores=np.full(positions.shape,-np.inf,dtype=np.float32)
        predictions=np.empty((len(final.users),10),dtype=np.int32)
        for start_row in range(0,len(final.users),cfg['batch_users']):
            n.check_time(deadline)
            rows=np.arange(start_row,min(start_row+cfg['batch_users'],len(final.users)))
            chosen=[positions[row][positions[row]>=0] for row in rows]
            block=final.features(rows,chosen)
            assert np.isfinite(block).all() and block.shape[1]==41
            scores=n.boost_predict(model,'catboost_d6',block,device,cfg['threads'])
            cursor=0
            for row,cols in zip(rows,chosen):
                items=final.candidates[row,cols]
                keep=top_indices(scores[cursor:cursor+len(cols)],final.catalog.ids[items],10)
                predictions[row]=final.catalog.ids[items[keep]]; cursor+=len(cols)
                short_scores[row,:len(cols)]=scores[cursor-len(cols):cursor]
        np.save(args.out/'final/short_scores.npy',short_scores)
        frame=pd.DataFrame(dict(user_id=final.users,item_id=[' '.join(map(str,row)) for row in predictions]))
        validate_submission(frame,final.sample,final.history)
        if not args.smoke:
            assert set(frame.user_id)==set(pd.read_csv(args.data/'test.csv',usecols=['user_id']).user_id)
        filename='smoke_submission.csv' if args.smoke else 'submission_R400.csv'
        path=args.out/filename;frame.to_csv(path,index=False)
        validate_submission(pd.read_csv(path,dtype={'user_id':'int32','item_id':str}),final.sample,final.history)
        np.savez_compressed(args.out/'final_predictions.npz',user_ids=final.users,predictions=predictions)
        assert report['input_sha256']=={name:sha256(args.data/name) for name in INPUTS}
        report.update(submission=str(path),submission_users=len(frame),submission_sha256=sha256(path),
                      source_data_unchanged=True,submission_validation='passed')
        save('smoke_completed' if args.smoke else 'completed')
    except BaseException:
        report['error']=traceback.format_exc();save('failed');raise
    finally:
        n.FEATURES=BASE


if __name__=='__main__':main()
