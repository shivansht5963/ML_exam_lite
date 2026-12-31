"""One bounded pass over the pilot on a single free Kaggle T4. No serving or publishing."""
import hashlib
import io
import json
from pathlib import Path
import random
import zipfile

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

root = Path('/kaggle/input')
manifest, = root.glob('**/folio_examples.jsonl')
folder = manifest.parent
examples = [json.loads(line) for line in manifest.read_text().splitlines()]
prompt = (folder/'folio_prompt.txt').read_text()
archive = zipfile.ZipFile(folder/'examples.zip') if (folder/'examples.zip').exists() else None
raw_prompt = (Path(__file__).parent/'raw_prompt.txt').read_text()
parent = '0314d6f5288d1de925b05ef982170252b2f9d66e74cd3ba1c096ddaf16b7a9e6'
weights = next(root.glob('**/folio-cache/weights'))
adapter, = root.glob('**/adapter_model.safetensors')
with adapter.open('rb') as src:
    if hashlib.file_digest(src,'sha256').hexdigest() != parent:
        raise ValueError('Unexpected parent adapter')
torch.manual_seed(83)
random.seed(83)
quant = json.loads((weights/'config.json').read_text())['quantization_config']
processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
base = AutoModelForImageTextToText.from_pretrained(
    weights, local_files_only=True, device_map={'':0}, dtype=torch.float16,
    quantization_config=BitsAndBytesConfig.from_dict({**quant,'bnb_4bit_compute_dtype':'float16'}))
base.requires_grad_(False)
model = PeftModel.from_pretrained(base, str(adapter.parent), is_trainable=True)
trainable = []
for name,param in model.named_parameters():
    if param.requires_grad:
        assert 'lora_' in name
        param.data = param.data.float()
        trainable.append(param)
model.print_trainable_parameters()


def batch(row, replay=False):
    path = row['path']
    image = Image.open(io.BytesIO(archive.read(path)) if archive else next(folder.rglob(path))).convert('RGB')
    content = [{'type':'image','image':image},{'type':'text','text':raw_prompt if replay else prompt}]
    text = processor.apply_chat_template([{'role':'user','content':content}],
                                         tokenize=False, add_generation_prompt=True)
    return processor(text=[text],images=[image],return_tensors='pt').to('cuda')


@torch.inference_mode()
def evaluate(tag):
    model.eval()
    scores = {}
    with open(tag+'.jsonl','w') as out:
        for row in examples:
            if row['split'] != 'test':
                continue
            inp = batch(row)
            pred = model.generate(**inp, use_cache=True, do_sample=False, max_new_tokens=105)
            raw = processor.batch_decode(pred[:,inp['input_ids'].shape[-1]:],skip_special_tokens=True)[0]
            target = row['target']
            try:
                obj = json.loads(raw)
                valid = isinstance(obj,dict) and obj.keys()==target.keys() and all(
                    type(obj[k]) is type(v) for k,v in target.items())
            except ValueError:
                valid = False
            flags = {'schema':valid,'exact':valid and obj==target,
                     'retained_text':valid and obj['text']==target['text']}
            if target['crossed']:
                flags['cancellations_exact'] = valid and obj['crossed'] and obj['text']==target['text']
            elif not target['uncertain']:
                flags['no_false_strike'] = valid and not obj['crossed']
            if target['diagram']:
                flags['diagram_exact'] = valid and obj['diagram']==target['diagram']
            if target['uncertain']:
                flags['review'] = valid and obj['uncertain']
            for k,v in flags.items():
                pair = scores.setdefault(k,[0,0])
                pair[0] += int(v)
                pair[1] += 1
            print(json.dumps({'path':row['path'],'output':raw,'scores':flags}),file=out,flush=True)
    print(tag,scores,flush=True)
    Path(tag+'.json').write_text(json.dumps(scores,indent=2))


evaluate('before')
model.train()
base.config.use_cache = False
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
optimizer = torch.optim.AdamW(trainable,lr=1e-5,foreach=False)
scaler = torch.amp.GradScaler('cuda')
rows = [(r,False) for r in examples if r['split']=='train']
rows += [(r,True) for r,_ in rows if r['case'] in ('plain','math','continued')]
random.shuffle(rows)
assert len(rows)==360
for step,(row,replay) in enumerate(rows,1):
    inputs = batch(row,replay)
    label = row['target']['text'] if replay else json.dumps(row['target'])
    tokens = processor.tokenizer(label+'<|im_end|>',add_special_tokens=False,return_tensors='pt').input_ids.to('cuda')
    ids = inputs['input_ids']
    inputs['input_ids'] = torch.cat([ids,tokens],dim=1)
    inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    inputs['labels'] = torch.cat([torch.full_like(ids,-100),tokens],dim=1)
    with torch.autocast('cuda',dtype=torch.float16):
        loss = model(**inputs,use_cache=False).loss
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    scaler.scale(loss/4).backward()
    if step % 4 == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable,.5)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    if step%20 == 0:
        print(step,loss.item(),flush=True)
model.save_pretrained('candidate',safe_serialization=True)
Path('candidate/parent.sha256').write_text(parent)
del optimizer, inputs, loss
torch.cuda.empty_cache()
base.gradient_checkpointing_disable()
base.config.use_cache = True
evaluate('after')
