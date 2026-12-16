import io
import json
import zipfile

import pytest
import yaml
from PIL import Image
from app.core.database import Base, Database
from app.core.errors import ValidationError
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.storage import Storage
from app.dataset.exchange.task_export import export_task


@pytest.fixture
def export_fixture(tmp_path):
    database=Database('sqlite:///'+str(tmp_path/'test.db'))
    Base.metadata.create_all(database.engine)
    storage=Storage(tmp_path,tmp_path)
    image=io.BytesIO();Image.new('RGB',(300,300)).save(image,format='PNG')
    path=storage.image_path('ds','im.png');path.write_bytes(image.getvalue())
    with database.session_factory() as session:
        session.add(Dataset(id='ds',name='classes',task_type='obb',protocol='claw_capsule_v2'))
        session.flush()
        for index,name in [(7,'rockbolt'),(19,'mesh'),(20,'coal')]:
            session.add(ClassLabel(id=name,dataset_id='ds',class_index=index,name=name,color='#48bb78'))
        session.flush()
        session.add(ImageItem(id='im',dataset_id='ds',file_name='im.png',storage_name='im.png',width=300,height=300,split='test',status='capsule_ready',review={'label_state':'capsule_ready','foreign_reviewed':True,'roi_reviewed':True,'segmentation_reviewed':True}))
        session.flush()
        for index,name in enumerate(['rockbolt','mesh','coal']):
            x=40+index*25
            session.add(Annotation(id=name,instance_id=name,image_id='im',dataset_id='ds',class_id=name,kind='material' if name=='coal' else 'foreign',type='obb',obb={'cx':x,'cy':50,'width':30,'height':8,'angle':0},source='manual',attributes={}))
        session.commit()
        yield session,storage
    database.dispose()


def unpack(path):
    with zipfile.ZipFile(path) as archive:
        return {name:archive.read(name) for name in archive.namelist()}


@pytest.mark.parametrize('mode,names,label_ids',[('detailed',['rockbolt','mesh','coal'],[0,1,2]),('merged_foreign',['foreign','coal'],[0,0,1])])
def test_yolo_modes_use_contiguous_matching_class_ids(export_fixture,mode,names,label_ids):
    session,storage=export_fixture
    files=unpack(export_task(session,storage,'ds',scope='obb',class_mode=mode))
    assert yaml.safe_load(files['data.yaml'])['names']==names
    labels=next(v for k,v in files.items() if k.startswith('labels/')).decode().splitlines()
    assert sorted(int(line.split()[0]) for line in labels)==label_ids
    mapping=json.loads(files['review/class_mapping.json'])
    assert mapping['names']==names and mapping['effective_mode']==mode


@pytest.mark.parametrize('mode,names,category_ids',[('detailed',['rockbolt','mesh','coal'],[1,2,3]),('merged_foreign',['foreign','coal'],[1,1,2])])
def test_coco_and_yolo_names_share_one_mapping(export_fixture,mode,names,category_ids):
    session,storage=export_fixture
    session.get(Dataset,'ds').task_type='segment'
    for annotation in session.query(Annotation).all():
        x=annotation.obb['cx']
        annotation.type='polygon';annotation.obb=None
        annotation.polygon=[[x-15,46],[x+15,46],[x+15,54],[x-15,54]]
    session.commit()
    files=unpack(export_task(session,storage,'ds',format='coco',scope='segment',class_mode=mode))
    coco=json.loads(files['annotations.json'])
    assert [row['name'] for row in coco['categories']]==names
    assert yaml.safe_load(files['data.yaml'])['names']==names
    assert sorted(a['category_id'] for a in coco['annotations'])==category_ids
    assert all(a['area']==240 for a in coco['annotations'])


def test_archive_keeps_concrete_class_metadata(export_fixture):
    session,storage=export_fixture
    files=unpack(export_task(session,storage,'ds',scope='archive',class_mode='merged_foreign'))
    mapping=json.loads(files['review/class_mapping.json'])
    assert mapping['requested_mode']=='merged_foreign' and mapping['effective_mode']=='detailed'
    assert mapping['names']==['rockbolt','mesh','coal']
    assert not any(name.startswith('labels/') for name in files)


def test_export_rejects_task_type_mismatch(export_fixture):
    session,storage=export_fixture
    with pytest.raises(ValidationError):export_task(session,storage,'ds',scope='segment')
    session.get(Dataset,'ds').task_type='segment';session.commit()
    with pytest.raises(ValidationError):export_task(session,storage,'ds',scope='obb')


def test_edited_clipped_frame_exports_current_polygon_not_stale_source_points(export_fixture):
    session,storage=export_fixture
    annotation=session.get(Annotation,'rockbolt')
    annotation.type='polygon';annotation.obb=None
    annotation.polygon=[[5,100],[15,90],[25,100],[5,120]]
    annotation.attributes={'original_type':'obb','original_points':[[0,100],[10,90],[20,100],[0,120]],'segmentation_ground_truth':False}
    session.commit()
    files=unpack(export_task(session,storage,'ds',scope='foreign'))
    lines=next(v for k,v in files.items() if k.startswith('labels/')).decode().splitlines()
    assert any(line.startswith('0 0.01666667 0.33333333') for line in lines)
