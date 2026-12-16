"""Export editable labels, then replay only explicitly reviewed samples with paired identities."""
from pathlib import Path
import csv,json,subprocess,sys
P=Path(__file__).resolve().parent
Q=P/'platform'
def replay():
    py=P.parents[1]/'.venv/Scripts/python.exe'
    exp=subprocess.run([str(py),'-B','-X','utf8','export_review.py'],cwd=Q,check=True,encoding='utf8',capture_output=True)
    print(exp.stdout,flush=True)
    folder=Path(exp.stdout.strip().splitlines()[-1]).resolve()
    if folder.parent!=(Q/'exports').resolve(): raise RuntimeError('导出路径异常')
    checked=folder/'reviewed.json'
    if not json.loads(checked.read_text(encoding='utf8')):
        print('本次仅导出备份。还没有同时确认胶囊完成与分割复核的图像，保留原有试验结果。')
        return
    result=P/'geometry/reviewed'/folder.name
    job=subprocess.run([sys.executable,'-B','-X','utf8',str(P/'geometry/replay.py'),'--reviewed',str(checked)],cwd=P)
    if (result/'audit.json').is_file():
        info=json.loads((result/'audit.json').read_text(encoding='utf8'))
        print('配对复算帧数',info['n_eligible'],'，排除及原因',info['exclusions'])
        if info['n_eligible']==0:return
    job.check_returncode()
    print('人工轮廓复算目录',result)
    with (result/'summary.csv').open(encoding='utf-8-sig') as fin:
        for row in csv.DictReader(fin):
            print(row['arm'],'一级位置', row['first'],'二级位置',row['second'],'参考框合格',row['gold_Q'],'轮廓复判合格',row['proxy_Q'],'拒抓',row['proxy_R'])
    print('原始网页仍显示冻结草稿，人工修订结果单独保存在以上目录。')
if __name__=='__main__':replay()
