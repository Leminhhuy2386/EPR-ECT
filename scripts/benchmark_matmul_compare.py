"""Paired direct/matmul timing in a new output directory; strict FP32."""
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pfl import paths
from pfl.data.sim import load_sim
from pfl.data.real import load_real
from pfl.data.features import FeatureConfig, real_inputs
from pfl.eval.template_search import (load_base_library, build_refined_library, compute_loco_gains_reference,
    score_scan_fixed_gain, score_scan_fixed_gain_matmul, verify_template_equivalence)
from pfl.physics.library import LibrarySurrogate
from pfl.physics.measurement import valid_mask
from pfl.models.cnn import MultitaskCNN
from pfl.finetune import load_pretrained
from pfl.semisup import GRID_TS
from benchmark_inference import time_fn, summarise_times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True); ap.add_argument('--reference-json', required=True)
    ap.add_argument('--out-dir', required=True); ap.add_argument('--devices', nargs='+', default=['cuda', 'cpu'])
    ap.add_argument('--cpu-threads', type=int, default=2); ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--warmup', type=int, default=3); ap.add_argument('--gpu-runs', type=int, default=30)
    ap.add_argument('--tolerance', type=float, default=1e-5)
    args = ap.parse_args()
    if args.cpu_threads < 1 or args.runs < 1 or args.gpu_runs < 1: ap.error('thread and run counts must be positive')
    if 'cuda' in args.devices and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ('manifest.json','latency.csv','verification.json')):
        raise FileExistsError('Use a fresh output directory; previous results are never overwritten')
    sim=load_sim(paths.sim_path(5,1)); real=load_real(paths.real_path()); sel=real.freq==5000.0
    rows=[]; verification=[]; builds=[]; raw={}
    for device in args.devices:
        dev=torch.device(device); mask=valid_mask(device=dev)
        verification_gate=verify_template_equivalence(sim, real, args.reference_json, dev)
        if not verification_gate['passed']: raise RuntimeError('Reference template verification failed')
        maps=torch.tensor(real.maps[sel],dtype=torch.float32,device=dev)
        base=load_base_library(sim,mask,dev)
        gains,_,_=compute_loco_gains_reference(maps,base.lib,base.shape_idx,base.wld,real.crack_id[sel],real.shape_idx[sel],real.wld[sel],mask)
        gain=float(gains[0]); model,xs,_=load_pretrained(args.checkpoint,dev); model.eval()
        fcfg=FeatureConfig('parity',border_null=True,smooth_sigma=0.0)
        def cnn():
            x=xs.transform(real_inputs(maps[:1],fcfg)); logits,reg=model(x)
            GRID_TS.inverse(MultitaskCNN.select_wld(reg,logits.argmax(1)))
        n=args.gpu_runs if device=='cuda' else args.runs
        with torch.no_grad(): t=time_fn(cnn,dev,args.warmup,n)
        rows.append({'device':device,'method':'cnn_end_to_end','n_templates':0,**summarise_times(t)}); raw[f'{device}_cnn']=t
        surrogate=LibrarySurrogate(sim.raw_hz,sim.shape_idx,sim.wld,dev)
        for factors in [(1,1,1),(2,1,1),(2,2,2)]:
            lib=base if factors==(1,1,1) else build_refined_library(surrogate,factors,mask,dev)
            if dev.type=='cuda': torch.cuda.synchronize(dev)
            t0=time.perf_counter(); norms=(lib.l0.flatten(1)**2).sum(1)
            if dev.type=='cuda': torch.cuda.synchronize(dev)
            norm_s=time.perf_counter()-t0
            # All scans for original grid; one scan for each refined grid. Compare all per-template minima and class winners.
            for i in range(len(maps) if factors==(1,1,1) else 1):
                g=float(gains[i]); direct=score_scan_fixed_gain(maps[i],lib.l0,g,mask)
                mat=score_scan_fixed_gain_matmul(maps[i],lib.l0,norms,g,mask)
                diff=float((direct-mat).abs().max().item())
                cls_d=[int(torch.argmin(direct[lib.shape_idx_t==k]).item()) for k in range(5)]
                cls_m=[int(torch.argmin(mat[lib.shape_idx_t==k]).item()) for k in range(5)]
                rec={'device':device,'templates':len(lib.l0),'scan':i,'max_abs_residual_diff':diff,
                     'global_index_equal':bool(direct.argmin().item()==mat.argmin().item()),'class_indices_equal':cls_d==cls_m}
                verification.append(rec)
                if diff>args.tolerance or not rec['global_index_equal'] or not rec['class_indices_equal']:
                    (out/'verification.json').write_text(json.dumps(verification,indent=2))
                    raise RuntimeError(f'Matmul equivalence failed: {rec}')
            wld=torch.as_tensor(lib.wld,dtype=torch.float32,device=dev)
            def matmul_fn():
                r=score_scan_fixed_gain_matmul(maps[0],lib.l0,norms,gain,mask)
                rc=torch.stack([r[lib.shape_idx_t==k].min() for k in range(5)]); j=r.argmin(); _=(rc.argmin(),wld[j])
            # Both methods use tensor-only indexing in timed scope.
            def direct_tensor_fn():
                r=score_scan_fixed_gain(maps[0],lib.l0,gain,mask)
                rc=torch.stack([r[lib.shape_idx_t==k].min() for k in range(5)]); j=r.argmin(); _=(rc.argmin(),wld[j])
            for name,fn in [('template_direct',direct_tensor_fn),('template_matmul',matmul_fn)]:
                t=time_fn(fn,dev,args.warmup,n); raw[f'{device}_{name}_{len(lib.l0)}']=t
                rows.append({'device':device,'method':name,'n_templates':len(lib.l0),**summarise_times(t)})
            builds.append({'device':device,'templates':len(lib.l0),'build_s':lib.build_time_s,'center_s':lib.precompute_l0_time_s,
                           'norm_s':norm_s,'centered_library_bytes':lib.l0.numel()*lib.l0.element_size(),
                           'norm_bytes':norms.numel()*norms.element_size()})
        del surrogate,lib,base
    pd.DataFrame(rows).to_csv(out/'latency.csv',index=False)
    (out/'verification.json').write_text(json.dumps(verification,indent=2))
    (out/'raw.json').write_text(json.dumps({'timings_ms':raw,'library':builds},indent=2))
    (out/'manifest.json').write_text(json.dumps({'status':'completed','config':vars(args),'torch':torch.__version__,
        'python':platform.python_version(),'platform':platform.platform(),'cpu_threads':torch.get_num_threads(),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'tf32':torch.backends.cuda.matmul.allow_tf32,'pack_sha256':os.environ.get('PFL_PACK_SHA256'),
        'input_sha256':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [args.checkpoint,args.reference_json,paths.sim_path(5,1),paths.real_path()]},
        'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__': main()
