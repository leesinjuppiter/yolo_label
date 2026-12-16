"""Correct capture-group metadata only; preserve annotation/review/version contents."""
import hashlib
import json
from pathlib import Path
import sqlite3
from collections import Counter


def fingerprint(connection):
    digest=hashlib.sha256()
    for table in ('annotations','annotation_revisions'):
        for row in connection.execute('SELECT * FROM '+table+' ORDER BY id' if table=='annotations' else 'SELECT * FROM '+table+' ORDER BY image_id,version'):
            digest.update(json.dumps(tuple(row),ensure_ascii=False).encode())
    for row in connection.execute('SELECT * FROM image_items ORDER BY id'):
        value=dict(row)
        value.pop('source_group_id')
        review=json.loads(value['review'])
        review.pop('reserved_group_split',None)
        value['review']=review
        digest.update(json.dumps(value,ensure_ascii=False,sort_keys=True).encode())
    return digest.hexdigest()


def main():
    workspace=Path(__file__).resolve().parents[2]
    connection=sqlite3.connect(workspace/'label/.local/labels.db')
    connection.row_factory=sqlite3.Row
    before=fingerprint(connection)
    report={}
    with connection:
        for dataset in ('d4911_raw','candidate_pool'):
            updates=group_updates=reserved_updates=0
            transitions=Counter()
            path=workspace/'dataset/manifests/datasets'/f'{dataset}.jsonl'
            for line in path.read_text(encoding='utf-8').splitlines():
                expected=json.loads(line)
                current=connection.execute('SELECT source_group_id,review FROM image_items WHERE id=?',(expected['id'],)).fetchone()
                review=json.loads(current['review'])
                new_reserved=expected.get('reserved_group_split')
                group_changed=current['source_group_id']!=expected['source_group_id']
                reserved_changed=review.get('reserved_group_split')!=new_reserved
                if not group_changed and not reserved_changed:continue
                if new_reserved:review['reserved_group_split']=new_reserved
                else:review.pop('reserved_group_split',None)
                connection.execute('UPDATE image_items SET source_group_id=?,review=? WHERE id=?',(expected['source_group_id'],json.dumps(review,ensure_ascii=False),expected['id']))
                updates+=1
                group_updates+=group_changed
                reserved_updates+=reserved_changed
                transitions[f"{current['source_group_id']} -> {expected['source_group_id']}"]+=1
            report[dataset]={'updated_images':updates,'source_group_changes':group_updates,'reserved_split_changes':reserved_updates,'group_transitions':dict(transitions)}
        after=fingerprint(connection)
        if before!=after:raise RuntimeError('Unexpected modification outside permitted group metadata')
    output=workspace/'dataset/reports/capture_group_correction.json'
    result={'source':'dataset/sources/sample_manifest.csv','datasets':report,'annotations_reviews_versions_unchanged':before==after,'preserved_content_sha256':before,'passed':True}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
