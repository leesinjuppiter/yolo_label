"""Small temporary datasets, using actual API, transforms and saved images. Model runs checked in Chrome."""
from io import BytesIO
import json
import zipfile

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
from app.main import create_app
from app.core.config import Settings


@pytest.fixture
def client(tmp_path):
    cfg=Settings(tmp_path,tmp_path/'data',tmp_path,'sqlite:///'+(tmp_path/'test.db').as_posix())
    # Use the project migrations for this temporary database.
    from dataclasses import replace
    from pathlib import Path
    with TestClient(create_app(replace(cfg,project_root=Path(__file__).resolve().parents[2]))) as c:
        yield c


def make(client,task):
    base='/api/datasets'
    ds=client.post(base,json=dict(name='paired-'+task,task_type=task)).json()
    root=base+'/'+ds['id']
    cls=client.post(root+'/classes',json={'name':'rockbolt'}).json()['id']
    b=BytesIO()
    Image.new('RGB',(320,240)).save(b,format='PNG')
    im=client.post(root+'/images/upload',files={'files':('rod.png',b.getvalue(),'image/png')}).json()['items'][0]
    return root,root+'/images/'+im['id'],cls


@pytest.mark.parametrize('task',['obb','segment'])
def test_paired_roundtrip(client,task):
    root,route,cls=make(client,task)
    points=[[69,110],[217,113],[231,126],[178,132],[69,128]]
    shape=client.post(route+'/sam3/fit',json={'polygon':points}).json()
    anno=dict(kind='foreign',class_id=cls,type='polygon' if task=='segment' else 'obb',
              polygon=points,source='sam',attributes={'sam3':{'points':[[94,120,1]]}})
    if task=='obb':
        anno.update(obb=shape['obb'])
    response=client.put(route+'/annotations', json={'expected_version':0,'annotations':[anno]})
    assert response.status_code==200,response.text
    rec,=client.get(route+'/annotations').json()
    assert rec['polygon']==points and rec['obb']==shape['obb']
    assert len(client.get(route+'/review').json()['rois'])==1
    assert client.put(route+'/annotations', json={'expected_version':0,'annotations':[anno]}).status_code==409
    for path,prefix in [(route+'/sam3/pairs.zip',''),(root+'/sam3/pairs.zip','frames/000000/')]:
        data=client.get(path)
        with zipfile.ZipFile(BytesIO(data.content)) as z:
            assert not z.testzip()
            p,=json.loads(z.read(prefix+'polygon.json'))['items']
            o,=json.loads(z.read(prefix+'obb.json'))['items']
            assert p['id']==o['id']==rec['id']
            assert o['obb']==shape['obb'] and o['capsule']['shape']=='capsule'
            m=cv2.imdecode(np.frombuffer(z.read(prefix+p['mask']),np.uint8),0)
            assert np.array_equal(m,cv2.fillPoly(np.zeros((240,320),np.uint8),[np.int32(points)],255))
    if task=='segment':
        rec['polygon'][2]=[257,129]
        saved=client.put(route+'/annotations',json={'expected_version':1,'annotations':[rec]})
        assert saved.status_code==200 and saved.json()[0]['obb']!=shape['obb']


def test_sam3_bad_prompts_and_boundaries(client):
    root,route,_=make(client,'obb')
    model=client.app.state.sam3
    model.configured=True
    for payload in ({'points':[[0,0,0]]},{'points':[[320,239,1]]},{'box':[0,0,0,0]},{'points':[[5,5,1]],'file':'x'}):
        assert client.post(route+'/sam3/predict',json=payload).status_code==422
    assert model.model is None
    assert client.post(route.replace(root,root+'x')+'/sam3/prepare',json={}).status_code==404
    assert client.post(route+'/sam3/fit',json={'polygon':[[20,20],[80,80],[20,80],[80,20]]}).status_code==422
    body={'polygon':[[20,20],[80,20],[80,80],[20,80]],'path':[[50,50]],'mode':'erase','radius':5}
    assert client.post(route+'/sam3/brush',json=body).status_code==422
    body['path']=[[50,15],[50,35]]
    assert client.post(route+'/sam3/brush',json=body).status_code==200
    body['path']=[[50,15],[50,85]]
    assert client.post(route+'/sam3/brush',json=body).status_code==422
    model.configured=False
    assert client.post(route+'/sam3/prepare',json={}).status_code==503
    assert client.get(route+'/annotations').json()==[]
