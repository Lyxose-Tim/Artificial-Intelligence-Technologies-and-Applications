from pathlib import Path
import hashlib, json, os, sys, datetime
import cv2, torch, numpy as np
proj=Path(os.environ['PROJ'])
from tapp.config import method_spec
from tapp.data.episodes import manifest_video_order
from tapp.data.loader import EpisodeDataset
from tapp.corpus import load_corpus
from tapp.evaluation import load_trained
from tapp.engine import setup_determinism

torch.set_num_threads(4)
cv2.setNumThreads(1)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ids = ['B0','B1','B2']
def run_id(j):
    return j+'_ssv2_s916'
def preds(j):
    return 'runs/eval-closed_'+run_id(j)+'/preds_closed.npz'
def digest(b):
    return hashlib.sha256(b).hexdigest()

needed=['reports/vis_list.json', 'episodes/ssv2/test.json', 'data/ssv2_small/annotations/test.txt', 'weights/ViT-B-16.pt', 'runs/B0_ssv2_s916/config.resolved.yaml', 'runs/B0_ssv2_s916/best_trainable.pt', 'runs/eval-closed_B0_ssv2_s916/preds_closed.npz', 'runs/B1_ssv2_s916/config.resolved.yaml', 'runs/B1_ssv2_s916/best_trainable.pt', 'runs/eval-closed_B1_ssv2_s916/preds_closed.npz', 'runs/B2_ssv2_s916/config.resolved.yaml', 'runs/B2_ssv2_s916/best_trainable.pt', 'runs/eval-closed_B2_ssv2_s916/preds_closed.npz']
hashes={'data/ssv2_small/annotations/test.txt': 'bffcf53a07a575c7dc7baf9ecca19f6705f6022476fba52462f232fc47db0118', 'episodes/ssv2/test.json': 'a45622898e773647e0e652755918a79b9bfd5c490d9173d419a37d6c4e92cc93', 'reports/vis_list.json': '4acef5c1714f72a84c06684718ab8fb802c73df0e4c21239fb7e6fe005bdad28', 'runs/B0_ssv2_s916/best_trainable.pt': '895df07dfc98a60a6ab9e0a47c1059e9b23052e364b649ad352852c86b71b144', 'runs/B0_ssv2_s916/config.resolved.yaml': '2ddf0b0e96a1bf313d36f32c5f97c8f64ff993e03f28f63d67df993b011cd1d8', 'runs/B1_ssv2_s916/best_trainable.pt': '8231ce977d1bb7e8458e9f543485020f254c49c43fa9f4c1de837ee5f0f09885', 'runs/B1_ssv2_s916/config.resolved.yaml': '148350545b372450ec3fc86018c2c92c2de632318feda67719b845f460507914', 'runs/B2_ssv2_s916/best_trainable.pt': '81cb3325796c6a2b45fc8fc10c7d087cf7918eab3aa894bce201cf22d0387cd8', 'runs/B2_ssv2_s916/config.resolved.yaml': '38114569cd42c97853ecd2433a4410eba144b12c4c1e30c096ee2ab78af2e7dd', 'runs/eval-closed_B0_ssv2_s916/preds_closed.npz': '43ec280461c911fb74d2a138f566cd8dc4f2b74ac6702131697e8e6503c076c8', 'runs/eval-closed_B1_ssv2_s916/preds_closed.npz': 'fee44c6aba2e169fb223620415fe91eb5c85e81fb16baf834f9cfcfd9f7b156c', 'runs/eval-closed_B2_ssv2_s916/preds_closed.npz': 'd82f9d5e2cf887e4a17c0455506564bc9321cddce279247e5cb1646b866c21f0', 'weights/ViT-B-16.pt': '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'}
for n in needed:assert digest((proj/n).read_bytes())==hashes[n],n
items=json.loads((proj/needed[0]).read_bytes())['items']
m=json.loads((proj/needed[1]).read_bytes())
assert len(items)==18 and m['annotation']==needed[2] and m['annotation_sha256']==hashes[needed[2]]
ds=EpisodeDataset(m,proj/'data/ssv2_small/frames',proj/needed[2])
plan={}
for item in items:
    ep=m['episodes'][item['episode_pos']]
    assert ds.rows[ep['query'][item['query_slot']][0]][0]==item['video']
    for k,frames in zip(manifest_video_order(ep),ep['frames']):
        plan.setdefault(k,set()).update(frames)
corpus=load_corpus('ssv2','T0')
info={'source':'cloud existing experiment, compiled from commit 53df1b7','torch':torch.__version__,'opencv':cv2.__version__,
      'device':torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU',
      'videos':len(plan),'frames':sum(map(len,plan.values())),'vis_list_sha256':hashes[needed[0]],
      'episodes':items,'checks':{}}
mat={}
with torch.no_grad():
    for j in ids:
        print('Loading',j)
        model,cfg=load_trained(run_id(j),dev)
        assert cfg['method']==j and cfg['corpus']=='T0'
        spec=method_spec(cfg)
        ref=dict(np.load(proj/preds(j)))
        errs={key:0. for key in ('vis','sem','fused','col_mass_max')}
        agree=0
        selected=0
        for item in items:
            p=item['episode_pos']
            q=item['query_slot']
            b=ds[p]
            c=int(b['y'][q])
            assert b['class_keys'][c]==item['class'] and ref['episode'][p]==b['episode']
            assert np.array_equal(b['frames'],ref['frames'][p]) and np.array_equal(b['y'],ref['y'][p])
            o=model(b['support'].to(dev), b['query'].to(dev), b['class_keys'],corpus,spec)
            assert np.array_equal(o['n_stages'].cpu().numpy(),ref['n_stages'][p])
            for key,t in [('vis',o['vis']),('sem',o['sem']),('fused',o['logits']),('col_mass_max',o['aux']['col_mass_max'])]:
                a=t.cpu().numpy()
                assert np.isfinite(a).all()
                errs[key]=max(errs[key],float(np.abs(a-ref[key][p]).max()))
                if key=='fused':
                    agree+=int((a.argmax(-1)==ref[key][p].argmax(-1)).sum())
                    selected+=int(a[q].argmax()==ref[key][p,q].argmax())
            P=o['P'][q,c,:,:int(o['n_stages'][c])].cpu().numpy()
            assert P.shape[0]==7 and np.isfinite(P).all() and P.min()>=0 and abs(P.sum()-1)<1e-5
            mat[j+'_'+item['video']]=P
        info['checks'][j]=dict(max_abs_error=errs,top1_matches=agree,queries=len(items)*5,selected_matches=selected)
        print(j,info['checks'][j])
        del model
assert len(mat)==54
info['generated_at']=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).isoformat(timespec='seconds')

data=json.dumps(dict(info=info,mat={k:v.tolist() for k,v in mat.items()}),separators=(',',':'))
print(digest(data.encode()))
print(data)
