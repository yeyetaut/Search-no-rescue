"""Inspect a trained model against the frozen validation annotations; never edits labels."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.yolo'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))


def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1])
    x2,y2=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,x2-x1)*max(0,y2-y1)
    area=lambda q:(q[2]-q[0])*(q[3]-q[1])
    return intersection/max(area(a)+area(b)-intersection,1e-9)


def evaluate(gt,preds,threshold):
    preds=[p for p in preds if p['confidence']>=threshold]
    used_gt,used_pred=set(),set()
    matches=[]
    # Confidence-ordered, one-to-one class-aware matching at IoU >= .5.
    for pi in sorted(range(len(preds)),key=lambda i:-preds[i]['confidence']):
        options=[(iou(g['xyxy'],preds[pi]['xyxy']),gi) for gi,g in enumerate(gt)
                 if gi not in used_gt and g['cls']==preds[pi]['cls']]
        if options:
            overlap,gi=max(options)
            if overlap>=.5:
                used_gt.add(gi);used_pred.add(pi);matches.append([gi,pi])
    missed=[]
    for gi,g in enumerate(gt):
        if gi in used_gt: continue
        options=sorted([(iou(g['xyxy'],p['xyxy']),pi) for pi,p in enumerate(preds)],reverse=True)
        overlap,pi=options[0] if options else (0,None)
        missed.append(dict(gt_index=gi,best_overlap=overlap,prediction=preds[pi] if pi is not None else None))
    return dict(predictions=preds,matches=matches,missed=missed,
                unmatched_predictions=[pi for pi in range(len(preds)) if pi not in used_pred])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True,help='Exported dataset with frozen annotations')
    parser.add_argument('--output',type=Path,required=True,help='New review directory')
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--split',default='val',choices=['val','test'],help='Frozen split to review')
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new review directory')
    from PIL import Image,ImageDraw,ImageFont
    from ultralytics import YOLO
    import torch
    snapshot=json.loads((args.dataset/'annotations_snapshot.json').read_text())
    records=[r for r in snapshot['images'] if r['split']==args.split]
    classes=snapshot['classes']
    out=args.output
    model=YOLO(args.weights)
    if [model.names[i] for i in range(len(model.names))] != classes:
        raise ValueError('Model class order does not match the annotation snapshot')
    out.mkdir(parents=True)
    device=args.device
    if device=='auto':
        device='0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    def image_path(row):
        return args.dataset/'images'/row['split']/'__'.join(Path(row['path']).parts)
    outputs=model.predict(source=[str(image_path(r)) for r in records],
                          imgsz=args.imgsz,conf=.05,iou=.7,device=device,verbose=False)
    try:
        font=ImageFont.truetype('DejaVuSans.ttf',20)
    except OSError:
        font=ImageFont.load_default(size=20)
    colors=['#1ace8d','#ffc247','#ff65d2','#60a8ff']
    summary={str(t):{c:Counter() for c in classes} for t in [.25,.5]}
    result=[]
    tiles=[]
    for row,pred in zip(records,outputs):
        boxes=[dict(cls=int(c),confidence=float(s),xyxy=list(map(float,b)))
               for b,c,s in zip(pred.boxes.xyxy.cpu().tolist(),pred.boxes.cls.cpu().tolist(),pred.boxes.conf.cpu().tolist())]
        gt=row['boxes'];evs={}
        for t in [.25,.5]:
            ev=evaluate(gt,boxes,t);evs[str(t)]=ev
            for g in gt:summary[str(t)][classes[g['cls']]]['ground_truth']+=1
            for p in ev['predictions']:summary[str(t)][classes[p['cls']]]['predictions']+=1
            for gi,pi in ev['matches']:summary[str(t)][classes[gt[gi]['cls']]]['tp']+=1
        result.append(dict(path=row['path'],ground_truth=gt,predictions=boxes,evaluations=evs))
        im=Image.open(image_path(row)).convert('RGB')
        width,height=im.size
        panel_height=height+28
        pair=Image.new('RGB',(width,2*panel_height),'#172036')
        for panel,items in enumerate([gt,evs['0.25']['predictions']]):
            img=im.copy();draw=ImageDraw.Draw(img)
            for bi,b in enumerate(items):
                x1,y1,x2,y2=b['xyxy'];color=colors[b['cls']]
                draw.rectangle((x1,y1,x2,y2),outline=color,width=3)
                label=f'{bi+1} {classes[b["cls"]]}'+(f' {b["confidence"]:.2f}' if 'confidence' in b else '')
                text_y=max(0,y1-24)
                width=draw.textlength(label,font=font)+8
                draw.rectangle((x1,text_y,min(im.width,x1+width),text_y+24),fill=color)
                draw.text((x1+3,text_y),label,font=font,fill='black')
            y=panel*panel_height
            pair.paste(img,(0,y+28))
            ImageDraw.Draw(pair).text((8,y+3),row['path']+(' | HUMAN LABELS' if panel==0 else ' | MODEL @ confidence 0.25; IoU matching 0.50'),font=font,fill='white')
        name='__'.join(Path(row['path']).with_suffix('').parts)
        pair.save(out/(name+'.jpg'))
        # Overview tile shows predictions; individual full-size pairs retain human labels too.
        tile=pair.crop((0,panel_height,im.width,2*panel_height)).resize((640,374))
        tiles.append(tile)
        print(row['path'], 'GT',len(gt),'pred',len(evs['0.25']['predictions']),'correct',len(evs['0.25']['matches']),flush=True)
    for key,rows in summary.items():
        for stats in rows.values():
            stats['fn']=stats['ground_truth']-stats['tp']
            stats['fp']=stats['predictions']-stats['tp']
            stats['precision']=stats['tp']/stats['predictions'] if stats['predictions'] else None
            stats['recall']=stats['tp']/stats['ground_truth'] if stats['ground_truth'] else None
    for i in range(0,len(tiles),4):
        sheet=Image.new('RGB',(1280,748),'white')
        for j,tile in enumerate(tiles[i:i+4]):sheet.paste(tile,((j%2)*640,(j//2)*374))
        sheet.save(out/f'overview_{i//4+1}.jpg')
    (out/'predictions.json').write_text(json.dumps(result,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
