"""One fixed real-observation witness for canonical known-zero padding."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from torch.utils._pytree import tree_map
from rlinf.models.embodiment import openpi_official
from rlinf.data.datasets.openpi_official.qtarget import qtarget_assets
from rlinf.data.datasets.openpi_official.image import preprocess_molmo_image
from rlinf.data.datasets.video import VideoFrameCache

ROOT=Path('/mnt/public/daibo/experiments/pi05_joint_corrected_20261115')
OLD=Path('/mnt/public/daibo/experiments/pi05_action_space_20261115')
MODEL=Path('/mnt/public/daibo/models/pi05_action_space_20261115/joint/step_001500/official_export')
out=ROOT/'validation';out.mkdir(exist_ok=True)
started=time.time()
fixture=out/'same_weights_contract';(fixture/'assets').mkdir(parents=True,exist_ok=True)
for name,target in [('model.safetensors',MODEL/'model.safetensors'),('assets/train_config.pkl',MODEL/'assets/train_config.pkl')]:
 p=fixture/name
 if not p.exists():p.symlink_to(target)
assets=qtarget_assets(OLD/'data/joint_delta')
(fixture/'assets/canonical_qtarget.json').write_text(json.dumps(assets,indent=2))
row=next(x for x in json.loads((OLD/'data/selected_train_eligibility.json').read_text()) if x['episode_index']==26171)
cache=VideoFrameCache()
images={}
for slot,feature in [('base_0_rgb','observation.images.randomized_zed2_analogue_1'),('left_wrist_0_rgb','observation.images.wrist')]:
 item=row['videos'][feature]
 raw=cache.read(str(Path('/mnt/public/daibo/datasets/20261109/molmobot')/item['path']),item['from_timestamp'],.5/15.15+1e-5)
 images[slot]=preprocess_molmo_image(raw)
images['base_1_rgb']=np.zeros((224,224,3),np.uint8);cache.close()
# Same physical generation anchor already recorded by the completed matched trial.
p=next((OLD/'evaluation/joint_step001500/lane0').glob('attempt_*/server/INPUT_*.json'),None)
if p is None:
 p=next((OLD/'evaluation/joint_step001500/lane0').rglob('INPUT_*.json'))
state=np.asarray(json.loads(p.read_text())['state'],dtype=np.float32)
obs={'state':state,'state_mask':np.ones(8,bool),'image':images,'image_mask':{'base_0_rgb':True,'left_wrist_0_rgb':True,'base_1_rgb':False},'prompt':row['task'],'source_schema':'molmobot'}
policy=openpi_official.get_model(OmegaConf.create({'model_path':str(fixture),'num_steps':10,'openpi_official':{'config_name':None,'freeze_vision':False}})).to('cuda:0').eval()
assert policy.physical_action_dim==8
inputs=policy._input_transform(obs)
batch=tree_map(lambda v:torch.as_tensor(np.asarray(v)[None],device='cuda:0'),inputs)
generator=torch.Generator(device='cuda:0').manual_seed(20261115)
noise=torch.randn((1,16,32),device='cuda:0',generator=generator)
original=policy.core.denoise_step
results={}
for label,width in [('legacy',None),('known_zero',8)]:
 trace=[]
 def observe(state,masks,cache,actions,timestep):
  trace.append({'t':float(timestep[0]),'padding_max_error':float((actions[...,8:]-timestep[:,None,None].clamp_min(0)*noise[...,8:]).abs().max())})
  return original(state,masks,cache,actions,timestep)
 policy.core.denoise_step=observe;policy.physical_action_dim=width
 rng=torch.cuda.get_rng_state().clone();noise_before=noise.clone()
 with torch.inference_mode():predicted=policy.default_forward(batch,noise=noise,num_steps=10)
 assert torch.equal(noise,noise_before) and torch.equal(torch.cuda.get_rng_state(),rng)
 assert torch.isfinite(predicted).all()
 results[label]={'trace':trace,'output_dtype':str(predicted.dtype),'final_padding_max':float(predicted[...,8:].abs().max()),'physical_norm':float(predicted[...,:8].norm()),'noise_unchanged':True,'rng_unchanged':True}
 if width is not None:
  assert max(x['padding_max_error'] for x in trace)==0
  assert torch.count_nonzero(predicted[...,8:])==0
result={'status':'passed','checkpoint':str(MODEL),'episode_index':26171,'source_episode_id':row['source_episode_id'],'camera':'actual training ZED1+wrist decoded through same VideoFrameCache/preprocess','state8':state.tolist(),'sampler_contract':assets['sampler_contract'],'results':results,'elapsed_seconds':time.time()-started,'closed_loop':False,'updates':0}
(out/'REAL_PADDING_WITNESS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
