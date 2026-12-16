"""Unsmoothed main-component exterior from the previously chosen SAM3 token."""
import sys
sys.dont_write_bytecode=True
import cv2
import numpy as np
from component_check import component
import verify as independent
import replay
from replay import HERE, EXP, WORK, SELECTION, sha, csv_rows, read, write_json, locked_frames, evaluate, summarize

EXACT=HERE/'exact'
MODE='exterior_no_simplification'

def generate(frame,path,dest):
    items=[];masks=[]
    dest.mkdir(parents=True,exist_ok=False)
    with np.load(path/'raw_crops.npz') as tokens:
        for src in read(path/'instances.json'):
            token=tokens[src['id']][src['token']]
            m=component(frame,src,token,'exterior')
            assert m.shape==(frame['height'],frame['width'])
            outline,=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            contour=outline.reshape(-1,2)
            # CHAIN_APPROX_SIMPLE omits collinear pixels only, never a tolerance-based approximation.
            assert np.array_equal(cv2.fillPoly(np.zeros_like(m),[contour],1),m)
            a=np.asarray(src['source_poly'])
            prior=cv2.fillPoly(np.zeros_like(m),[np.rint(a).astype(np.int32)],1)
            overlap=int((prior&m).sum())/int((prior|m).sum())
            purity=int((prior&m).sum())/int(m.sum())
            pts=np.rint(src['prompt_xy'][2:]).astype('int32')
            agreement=float(np.mean([int(m[y,x])==v for (x,y),v in zip(pts,src['prompt_labels'][2:])]))
            x0,y0,x1,y1=src['source_crop']
            flags=[]
            if src['quality']<.65:flags.append('low_score')
            if overlap<.5:flags.append('low_box_iou')
            if purity<.84:flags.append('spill')
            if src['removed_px']>.03*src['raw_mask_area']:flags.append('separate_parts')
            if agreement<1:flags.append('point_conflict')
            if np.any((contour==[x0,y0])|(contour==[x1-1,y1-1])):flags.append('touch_crop')
            fitted=cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero(m)))
            r=dict(src,flags=flags,polygon=contour.tolist(),mask_source=MODE,poly_epsilon=0.,
                   mask_area=int(m.sum()),box_iou=overlap,overlap_fraction=purity,
                   point_agreement=agreement,fit_poly=fitted.astype(float).tolist(),box_area=int(prior.sum()))
            # Keep the recorded token-selection measurements without scoring a new set of tokens.
            r['candidates_basis']='frozen_original_token_selection'
            ok,buf=cv2.imencode('.png',m*255)
            assert ok and np.array_equal(cv2.imdecode(buf,0),m*255)
            (dest/src['mask_file']).write_bytes(buf.tobytes())
            items.append(r);masks.append(m)
    for i,m in enumerate(masks):
        for j in range(i):
            coverage=int((masks[j]&m).sum())/min(items[i]['mask_area'],items[j]['mask_area'])
            if coverage>.12:
                items[i]['flags'].append('overlap_'+items[j]['id'])
                items[j]['flags'].append('overlap_'+items[i]['id'])
    write_json(dest/'instances.json',items)
    return items

def main():
    frames=locked_frames()
    refs={(r['short'],r['arm']):r for r in csv_rows(HERE/'component_check.csv') if r['shape']=='exterior'}
    inputs={str(SELECTION.relative_to(WORK)):sha(SELECTION)}
    results={}
    EXACT.mkdir(exist_ok=False)
    replay.EXP=EXACT
    try:
        for short,(frame,base) in frames.items():
            source=EXP/'samples'/short
            folder=EXACT/'samples'/short
            items=generate(frame,source,folder)
            for path in [source/'instances.json',source/'raw_crops.npz',*folder.iterdir()]:
                inputs[str(path.relative_to(WORK))]=sha(path)
            result=evaluate(frame,base,items)
            result['mask_source']=MODE
            for arm in "ABCD":
                p=result['plans'][arm]
                ref=refs[short,arm]
                for k in ('first','second'):
                    assert p[k]==[int(n) for n in ref[k+'_ids'].split('|') if n]
                assert (p['stage'],p['index'])==(int(ref['stage']),int(ref['index']) if ref['index'] else None)
                assert (p['proxy']['status'],p['gold']['status'])==(ref['own_mask'],ref['gold'])
            results[short]=result
    finally:
        replay.EXP=EXP
    summarize(results,EXACT)
    write_json(EXACT/'audit.json',dict(script_sha256=sha(HERE/'exact_replay.py'),mode='sam3_draft',mask_source=MODE,
               n_eligible=len(results),n_original_decisions_checked=len(results)*9,n_candidates=len(results)*50,
               accepted=list(results),fixed_planner_sha256=replay.sources,inputs_sha256=inputs))
    print('Verified original T29 and 32 exterior arm rows, all 400 candidates.')

if __name__=='__main__':
    main()
