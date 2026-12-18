#!/usr/bin/env python3
"""Replay the frozen dyMEAN runner without changing original results.
Capture final X/S for the preselected 100 pilot occurrences; independently
export through official generate.to_cplx. Audit all 9500 occurrence identities
and report, but do not silently replace or exclude, non-pilot sequence changes.
No refitting or training. verify-dymean must still pass the original 0.002 A
raw-coordinate gate for all 100 pilots; this is not a full-cohort exact replay.
"""
import argparse, ast, copy, csv, hashlib, json, os, re, sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def key(r):
    return r['sample_id'], str(int(r['candidate_index']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--original', required=True)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--pilot', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', type=int, default=0)
    a = ap.parse_args()
    old, repo, out = map(lambda x: Path(x).resolve(), (a.original, a.repo, a.out))
    if out.exists():
        raise RuntimeError('Use a fresh --out directory; no original output will be overwritten')
    if out == old or old in out.parents:
        raise RuntimeError('Use a separate output directory outside original result root')
    runner = old/'runner_frozen.py'
    expected = re.search(r'\b[0-9a-fA-F]{64}\b', (old/'runner.sha256').read_text()).group().lower()
    assert sha(runner) == expected, 'Frozen runner SHA256 mismatch'
    meta = json.loads((old/'run_metadata.json').read_text())
    assert (meta['n_samples'], meta['num_seq_per_target'], meta['batch_size'], meta['base_seed']) == (950, 10, 16, 2026)
    assert meta['joint_X_S_saved_from_same_model_sample_call'] is True
    pilot_rows = read(a.pilot)
    pilot = {key(r):r for r in pilot_rows}
    assert len(pilot_rows) == len(pilot) == 100 and len({k[0] for k in pilot}) == 10
    assert all({k[1] for k in pilot if k[0] == s} == set(map(str,range(10))) for s in {k[0] for k in pilot})
    cache = old.parent/'cache'
    assert (cache/'part_0.pkl').is_file(), 'Original cache not found'
    tracked = [runner, old/'run_metadata.json', old/'dymean_native_structure_manifest.csv', Path(a.pilot).resolve(), Path(meta['checkpoint']), Path(meta['test_set']), Path(meta['manifest']), cache/'part_0.pkl', repo/'generate.py', repo/'data/dataset.py', repo/'data/pdb_utils.py', repo/'models/dyMEAN/dyMEAN_model.py']
    before = {str(p):sha(p) for p in tracked}
    # The one injection point is the exact frozen runner line in the audit log.
    source = runner.read_text()
    pattern = r'(?m)^([ \t]*)gen_cplx = to_cplx\(ori_cplx, x_ids\.tolist\(\), s_ids_t\.tolist\(\)\)[ \t]*$'
    matches = list(re.finditer(pattern, source))
    assert len(matches) == 1, 'Unexpected frozen runner; do not guess injection location'
    m = matches[0]
    injected = source[:m.start()] + m[1] + '_audit_capture(sid, draw_id, x_ids, s_ids_t, row, info, ori_cplx)\n' + m[0] + source[m.end():]
    ast.parse(injected)
    out.mkdir(parents=True)
    evidence_dir = out/'official_evidence'; evidence_dir.mkdir()
    (out/'runner_instrumented.py').write_text(injected)
    os.chdir(repo); sys.path.insert(0, str(repo))
    import torch
    captured = {}

    def capture(sid, draw_id, x, s, row, info, ori):
        k = (str(sid), str(int(draw_id)))
        if k not in pilot: return
        assert k not in captured, f'duplicate capture {k}'
        p = pilot[k]
        assert row['candidate_id'] == p['candidate_id'], f'candidate identity {k}'
        assert row['heavy_seq'] == p['heavy_seq'] and row['light_seq'] == p['light_seq'], f'REPLAY SEQUENCE MISMATCH {k}'
        assert Path(info['reference_pdb']).resolve() == Path(p['reference_pdb']).resolve(), f'template path mismatch {k}'
        assert x.ndim == 3 and x.shape[0] == s.numel() and x.shape[2] == 3 and s.ndim == 1 and torch.isfinite(x).all(), f'invalid X/S {k}'
        # No model sampling occurs in this hook: it is in post-draw export.
        captured[k] = (x.detach().cpu().clone(), s.detach().cpu().clone(), copy.deepcopy(ori), str(Path(info['reference_pdb']).resolve()))

    args = [str(runner), '--ckpt', meta['checkpoint'], '--test-set', meta['test_set'], '--manifest', meta['manifest'], '--out-dir', str(out/'replay'), '--cache-dir', str(cache), '--expected-samples', '950', '--num-seq-per-target', '10', '--batch-size', '16', '--num-workers', '0', '--seed', '2026', '--gpu', str(a.gpu)]
    (out/'replay_provenance.json').write_text(json.dumps(dict(command=args, input_sha256=before, torch=torch.__version__, python=sys.version, frozen_sha256=expected, instrumented_sha256=sha(out/'runner_instrumented.py')),indent=2)+'\n')
    assert str(torch.__version__) == meta['torch'], f'torch version differs: {torch.__version__} vs {meta["torch"]}'
    sys.argv = args
    g = {'__name__':'__main__','__file__':str(runner),'_audit_capture':capture}
    try:
        exec(compile(injected,str(runner),'exec'), g)
    except SystemExit as e:
        if e.code not in (0,None): raise
    assert set(captured) == set(pilot), 'Missing captured pilot X/S'
    assert all(sha(p)==v for p,v in before.items()), 'Original input changed during replay'
    # Audit all identities. Only the preregistered pilot is the scope of
    # the official-export gate; do not equate it with full exact reproduction.
    old_rows=read(old/'dymean_native_structure_manifest.csv')
    new_rows=read(out/'replay'/'dymean_native_structure_manifest.csv')
    oo={key(r):r for r in old_rows}; nn={key(r):r for r in new_rows}
    assert len(old_rows)==len(new_rows)==len(oo)==len(nn)==9500 and set(oo)==set(nn), 'Replay occurrence population mismatch'
    assert all(r['candidate_id']==nn[k]['candidate_id'] for k,r in oo.items()), 'Replay candidate identity mismatch'
    fields=('heavy_seq','light_seq','candidate_seq')
    mismatches=[]
    for k,r in sorted(oo.items()):
        changed=[col for col in fields if r[col]!=nn[k][col]]
        if changed:
            mismatches.append(dict(sample_id=k[0],candidate_index=k[1],candidate_id=r['candidate_id'],pilot=int(k in pilot),changed_fields=';'.join(changed)))
    with open(out/'full_sequence_mismatches.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','candidate_index','candidate_id','pilot','changed_fields']);w.writeheader();w.writerows(mismatches)
    assert not any(r['pilot'] for r in mismatches), 'Pilot replay sequence mismatch: do not replace or resample pilot'
    exact=sum(sha(oo[k]['native_pdb'])==sha(nn[k]['native_pdb']) for k in oo)
    print(f'[FULL REPLAY DIAGNOSTIC] sequence_equal={9500-len(mismatches)}/9500; mismatches={len(mismatches)}; byte-identical PDBs={exact}/9500',flush=True)
    print('[PILOT] All 100 original occurrence sequences reproduced; coordinate gate still required',flush=True)
    from generate import to_cplx as official_export
    import inspect
    assert Path(inspect.getsourcefile(official_export)).resolve()==repo/'generate.py', 'Wrong official exporter imported'
    rows=[]
    for k,(x,s,ori,template) in sorted(captured.items()):
        stem=f'{k[0]}__{int(k[1]):03d}'
        pt=evidence_dir/(stem+'.pt'); pdb=evidence_dir/(stem+'.pdb')
        torch.save(dict(sample_id=k[0],candidate_index=int(k[1]),X=x,S=s),pt)
        c=official_export(ori,x.tolist(),s.tolist())
        assert c.get_heavy_chain().get_seq()==pilot[k]['heavy_seq'] and c.get_light_chain().get_seq()==pilot[k]['light_seq']
        c.to_pdb(str(pdb))
        rows.append(dict(sample_id=k[0],candidate_index=k[1],official_pdb=str(pdb),origin='exact_replay_final_XS_official_export',xs_pt=str(pt),xs_sha256=sha(pt),input_template=template,input_template_sha256=sha(template)))
    with open(evidence_dir/'dymean_evidence.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'replay_summary.json').write_text(json.dumps(dict(replayed_occurrences=9500,full_sequence_equal=9500-len(mismatches),full_sequence_mismatch=len(mismatches),full_sequence_mismatch_targets=len({r['sample_id'] for r in mismatches}),byte_identical_pdbs=exact,pilot_sequence_equal=100,pilot_evidence_rows=len(rows),scope='preselected 100 pilot occurrences only',full_coordinate_replay_verified=False,note='Nonpilot differences retained in full_sequence_mismatches.csv. Original cohort unchanged. Run verify-dymean to check all 100 official PDBs against original raw coordinates.'),indent=2)+'\n')
    print('[DONE] Evidence captured for frozen pilot. Full replay not certified. Run verify-dymean in xabgen.')

if __name__=='__main__': main()
