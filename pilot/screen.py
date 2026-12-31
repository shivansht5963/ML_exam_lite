"""Offline review triage experiment. Never deletes text or awards marks."""
import io
import json
from pathlib import Path
import sys
import zipfile
from collections import Counter
import numpy as np
from PIL import Image
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix


def features(image):
    ink = np.asarray(image.convert('L').resize((240,92))) < 170
    row, col = ink.sum(1), ink.sum(0)
    runs = np.zeros_like(row)
    longest = runs.copy()
    for line in ink.T:
        runs = (runs+1)*line
        longest = np.maximum(longest,runs)
    return np.concatenate([np.sort(a)[::-1][:20] for a in (row,col,longest)] +
                          [np.array([(a>0).sum(),a.mean(),a.std()]) for a in (row,col,longest)] +
                          [np.array([ink[:,100:146].sum(),ink[:,160:].sum(),ink[:,:80].sum()])])


def main(folder, school):
    rows = [json.loads(line) for line in (folder/'folio_examples.jsonl').read_text().splitlines()]
    with zipfile.ZipFile(folder/'examples.zip') as arc:
        x = np.stack([features(Image.open(io.BytesIO(arc.read(r['path'])))) for r in rows])
    # External distribution check. These word regions have no verified cancellation label.
    annotations = json.loads((school/'school-train.json').read_text())
    boxes = {}
    for ann in annotations['annotations']:
        if ann['category_id']==0 and not ann['attributes']['occluded']:
            pts = ann['segmentation'][0]
            box = tuple(map(int,(min(pts[::2]),min(pts[1::2]),max(pts[::2]),max(pts[1::2]))))
            if box[2]-box[0] > 110 and box[3]-box[1]>35:
                boxes.setdefault(ann['image_id'],[]).append(box)
    words = [[],[],[]]
    with zipfile.ZipFile(school/'school.zip') as pages:
        for i,page in enumerate(annotations['images'][:60]):
            with Image.open(io.BytesIO(pages.read('images/'+page['file_name']))) as img:
                for bbox in boxes.get(page['id'],[])[:10]:
                    words[i//20].append(features(img.crop(bbox)))
    old,extra,real = words
    result = {}

    models = {}
    for task in ('review_strike','diagram'):
        y = np.array([bool(r['target']['diagram']) if task=='diagram' else
                      r['target']['crossed'] or r['target']['uncertain'] for r in rows])
        train,val,test = [np.array([r['split']==s for r in rows]) for s in ['train','validation','test']]
        clf = ExtraTreesClassifier(n_estimators=180,random_state=17,class_weight='balanced')
        if task == 'diagram':
            # Use annotated pupil words as diagram negatives, never as strike labels.
            clf.fit(np.vstack([x[train],old]),np.r_[y[train],np.zeros(len(old),dtype=bool)])
        else:
            clf.fit(x[train],y[train])
        p = clf.predict_proba(x)[:,1]
        def cost(thresh):
            tn,fp,fn,tp = confusion_matrix(y[val],p[val]>=thresh).ravel()
            misses = int((clf.predict_proba(extra)[:,1]>=thresh).sum()) if task=='diagram' else 0
            return 3*fn+fp+misses
        threshold = min([.2,.3,.4,.5,.6,.7],key=cost)
        models[task] = (clf,threshold)
        pred = p>=threshold
        tn,fp,fn,tp = map(int,confusion_matrix(y[test],pred[test]).ravel())
        result[task] = dict(threshold=threshold,tp=tp,fn=fn,fp=fp,tn=tn,
                            errors=Counter(r['case'] for r,m in zip(rows,test & (y!=pred)) if m))
    joblib.dump(models,folder.parent/'triage.joblib',compress=3)
    result['unlabelled_word_check'] = dict(count=len(real),**{
        task:int((clf.predict_proba(real)[:,1]>=th).sum()) for task,(clf,th) in models.items()})
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
