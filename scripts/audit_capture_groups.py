"""Read-only guard audit using the authoritative source capture-group manifest."""
import csv
import json
from pathlib import Path
import sqlite3
import sys
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from sqlalchemy import create_engine,select
from sqlalchemy.orm import Session
from app.core.models import ImageItem
from app.dataset.images import check_split
from app.core.errors import ValidationError


def main():
    workspace=Path(__file__).resolve().parents[2]
    root=workspace/'dataset'
    with (root/'sources/sample_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        groups={Path(r['source_image']).name:r['capture_group'] for r in csv.DictReader(stream)}
    database=workspace/'label/.local/labels.db'
    engine=create_engine('sqlite://',creator=lambda:sqlite3.connect(database.as_uri()+'?mode=ro',uri=True))
    mismatches=[]
    rejected=Counter()
    allowed_groups=set()
    with Session(engine) as session:
        for image in session.scalars(select(ImageItem).where(ImageItem.dataset_id.in_(['d4911_raw','candidate_pool']))):
            if groups[image.file_name]!=image.source_group_id:mismatches.append(image.id)
            reserved=image.review.get('reserved_group_split')
            if not reserved:mismatches.append(image.id+':missing_reserved')
            bad='train' if reserved!='train' else 'test'
            try:check_split(session,image,bad)
            except ValidationError:rejected[image.dataset_id]+=1
            else:mismatches.append(image.id+':guard_allowed_conflict')
            if image.source_group_id not in allowed_groups:
                check_split(session,image,reserved)
                allowed_groups.add(image.source_group_id)
    engine.dispose()
    report={'read_only':True,'authoritative_source':'sources/sample_manifest.csv','source_group_mismatches_or_guard_errors':mismatches,'cross_split_attempts_rejected':dict(rejected),'correct_reserved_assignment_checked_groups':len(allowed_groups),'passed':not mismatches}
    (root/'reports/capture_group_guard_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if mismatches:raise SystemExit(1)


if __name__=='__main__':main()
