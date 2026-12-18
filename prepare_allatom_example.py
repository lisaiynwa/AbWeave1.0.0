#!/usr/bin/env python3
"""Freeze a graph's exact PDB/mmCIF template; validate mapping before publishing PDB."""
import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def convert_mmcif(source, dest, chains):
    # Use author identifiers, not label_asym_id or label_seq_id.
    from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select
    import numpy as np

    structure = MMCIFParser(QUIET=True, auth_chains=True,
                            auth_residues=True).get_structure('template', str(source))
    models = list(structure.get_models())
    need(len(models) == 1, 'mmCIF must contain exactly one model; do not select a model silently')
    available = {str(c.id) for c in models[0]}
    need(set(chains) <= available,
         f'Graph chains missing from mmCIF author identifiers: {sorted(set(chains)-available)}; '
         f'available={sorted(available)}')
    need(all(len(c) == 1 for c in chains),
         'Graph contains chain identifiers not representable in legacy PDB; explicit verified remapping required')

    class GraphChains(Select):
        def accept_chain(self, chain):
            return int(chain.id in chains)

    def atom_records(model):
        result = {}
        for c in model:
            if c.id not in chains:
                continue
            for r in c.get_unpacked_list():
                for a in r.get_unpacked_list():
                    key = (c.id, r.id, r.resname, a.name, a.altloc)
                    need(key not in result, f'Duplicate atom identity: {key}')
                    coord = np.asarray(a.coord, dtype=np.float64)
                    need(np.isfinite(coord).all(), f'Nonfinite atom coordinate: {key}')
                    result[key] = coord
        return result

    before = atom_records(models[0])
    need(bool(before), 'No atoms in selected graph chains')
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(dest), select=GraphChains())
    parsed = PDBParser(QUIET=True, PERMISSIVE=False).get_structure('converted', str(dest))
    after_models = list(parsed.get_models())
    need(len(after_models) == 1, 'Converted PDB model count differs')
    after = atom_records(after_models[0])
    need(before.keys() == after.keys(),
         f'Atom identities changed on conversion: lost={list(before.keys()-after.keys())[:5]}; '
         f'added={list(after.keys()-before.keys())[:5]}')
    max_delta = max(float(np.linalg.norm(before[k]-after[k])) for k in before)
    # PDB coordinate precision is three decimal places. Allow float32 parsing roundoff.
    need(max_delta <= 0.002, f'Unexpected coordinate change on conversion: {max_delta} A')
    return {'source_format': 'mmCIF', 'author_chain_ids': True,
            'author_residue_ids': True, 'selected_chains': list(chains),
            'source_model_count': len(models), 'selected_atom_count': len(before),
            'converted_atom_count': len(after), 'max_atom_coordinate_delta_A': max_delta,
            'atom_identity_roundtrip': 'PASS'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph', type=Path, required=True)
    p.add_argument('--template', type=Path, help='Exact original graph template (PDB or mmCIF), not a different reference structure')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    repo = Path(__file__).resolve().parent
    import torch
    graph = a.graph.resolve(strict=True)
    sample = torch.load(graph, map_location='cpu')
    sid = str(sample.get('sample_id', graph.stem))
    need(sid == graph.stem, 'Graph filename and sample_id disagree')
    meta = sample.get('meta', {})
    meta = meta if isinstance(meta, dict) else {}
    fields = {f'{label}.{k}': str(obj[k]) for label, obj in [('sample',sample), ('meta',meta)]
              for k in ('pdb_path','template_pdb') if isinstance(obj.get(k), (str,Path)) and str(obj[k])}
    if a.template:
        template = a.template.resolve(strict=True)
        selection = 'author_explicit_original_template'
    else:
        hits = sorted({Path(x).resolve() for x in fields.values() if Path(x).is_absolute() and Path(x).is_file()})
        need(hits and len({sha(x) for x in hits}) == 1,
             'No unique accessible original template in graph metadata. Provide --template after checking: '+repr(fields))
        template = hits[0]
        selection = 'graph_metadata_exact_path'
    need(template.is_file(), 'Template missing')
    spec = importlib.util.spec_from_file_location('allatom_engine',repo/'scripts/postprocess/allatom_engine_v9_portable.py')
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    h,l,ag = m.resolve_role_chains_from_pt(sample)
    chains = list(dict.fromkeys([h,l,*ag]))
    mask = sample['node_mask_design'].bool()
    idx = mask.nonzero(as_tuple=False).view(-1).tolist()
    need(bool(idx), 'No design positions')
    out = a.out.resolve()
    need(not out.exists(), 'Output directory exists; refusing overwrite')
    out.parent.mkdir(parents=True,exist_ok=True)
    src_sha = sha(template)
    # Commit output only after conversion, residue mapping and chain checks pass.
    with tempfile.TemporaryDirectory(prefix='.template_work_',dir=out.parent) as tmp:
        work = Path(tmp)/'verified'
        work.mkdir()
        dest = work/'template.pdb'
        if template.suffix.lower() in ('.cif','.mmcif'):
            conversion = convert_mmcif(template,dest,chains)
            print('[PASS] mmCIF -> PDB:',json.dumps(conversion),flush=True)
        elif template.suffix.lower() in ('.pdb','.ent'):
            shutil.copy2(template,dest)
            need(src_sha == sha(dest),'Template copy mismatch')
            conversion = {'source_format':'PDB','conversion':'none; byte-identical copy'}
        else:
            raise RuntimeError('Unsupported template extension: '+template.suffix)
        need(src_sha == sha(template),'Original template changed during processing')
        mapped,info = m.map_design_nodes_by_ca_coordinate(sample,dest,mask,'A'*len(idx),max_dist=2.0)
        need(mapped is not None and len(mapped)==len(idx) and len(set(mapped))==len(idx),
             'Template coordinate mapping failed: '+repr(info))
        need([x[0] for x in mapped]==[str(sample['node_chain_id_str'][i]).strip() for i in idx],
             'Template design-chain identity disagrees')
        # Require the stricter mapper installed in the preceding release patch.
        need(info.get('matched_graph_nodes') == int(mask.numel()) and info.get('ca_mapping_unmatched') == 0
             and info.get('ca_mapping_duplicate_hits') == 0,
             'Strict all-node mapper required; apply patch_abweave_allatom_mapping.py first')
        qc = m.complex_interface_qc(dest,h,l,ag,cutoff=5.0)
        m.require_complex_retained(qc,h,l,ag,'example template')
        info['template']='template.pdb'
        with (work/'template_map.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['sample_id','pdb_path']);w.writeheader();w.writerow({'sample_id':sid,'pdb_path':'template.pdb'})
        with (work/'design_residue_mapping.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['graph_node_index','pdb_chain','pdb_resseq','pdb_icode'])
            w.writerows((i,*k) for i,k in zip(idx,mapped))
        report={'status':'PASS_TEMPLATE_MAPPING','sample_id':sid,'selection':selection,
                'source_template_basename':template.name,'source_template_sha256':src_sha,
                'template_sha256':sha(dest),'graph_sha256':sha(graph),
                'heavy_chain':h,'light_chain':l,'antigen_chains':ag,'n_design_positions':len(idx),
                'conversion':conversion,'design_CA_mapping':info}
        (work/'template_qc.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        need(not out.exists(),'Output appeared during validation; refusing overwrite')
        work.rename(out)
        print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
