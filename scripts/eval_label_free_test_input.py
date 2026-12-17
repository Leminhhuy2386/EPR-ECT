"""Evaluate existing pretrained models with and without label-dependent test preprocessing.
This is a test-time stress test, not a fully label-free retraining experiment.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pfl import paths
from pfl.data.sim import load_sim
from pfl.data.splits import legacy_percent_split
from pfl.data.features import FeatureConfig, two_channel
from pfl.finetune import load_pretrained
from pfl.physics.forward import probe_transform
from pfl.physics.constants import SHAPES


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoints',nargs='+',required=True)
    ap.add_argument('--out',required=True); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=ap.parse_args(); out=Path(args.out)
    if out.exists(): raise FileExistsError('Use a new output file')
    sim=load_sim(paths.sim_path(5,1)); dev=torch.device(args.device); rows=[]
    for path in args.checkpoints:
        model,xs,cfg=load_pretrained(path,dev); model.eval()
        idx=legacy_percent_split(sim.shape_idx,float(cfg['percent']),int(cfg.get('split_seed',42))).test
        y=sim.shape_idx[idx]; pred_by_mode={}
        for mode in ('label_dependent','no_label_flip'):
            all_pred=[]
            for inds in np.array_split(idx, max(1,(len(idx)+255)//256)):
                raw=torch.as_tensor(sim.raw_hz[inds],dtype=torch.float32,device=dev)
                labels=torch.as_tensor(sim.shape_idx[inds],device=dev) if mode=='label_dependent' else None
                # The no-label mode never reads labels when constructing model inputs.
                ch=probe_transform(raw,labels)
                x=xs.transform(two_channel(ch,FeatureConfig('parity',border_null=True,smooth_sigma=0.0),'sim'))
                with torch.no_grad(): logits,_=model(x)
                all_pred.extend(logits.argmax(1).cpu().tolist())
            pred=np.asarray(all_pred); pred_by_mode[mode]=pred
            for c in range(len(SHAPES)):
                m=y==c; rows.append({'checkpoint':path,'seed':cfg['seed'],'mode':mode,'class':SHAPES[c],
                    'n':int(m.sum()),'correct':int((pred[m]==y[m]).sum()),'accuracy':float((pred[m]==y[m]).mean())})
            rows.append({'checkpoint':path,'seed':cfg['seed'],'mode':mode,'class':'all','n':len(y),
                'correct':int((pred==y).sum()),'accuracy':float((pred==y).mean())})
        print(path, 'predictions_changed:',int((pred_by_mode['label_dependent']!=pred_by_mode['no_label_flip']).sum()),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False)
    print('Test-time stress test only: models and training preprocessing remain unchanged.')

if __name__=='__main__': main()
