"""Single click local launcher. Reuse a running workspace, never take over another port."""
from pathlib import Path
import sys,subprocess,os,time,json
from urllib.request import build_opener,ProxyHandler
import socket,webbrowser

here=Path(__file__).resolve().parent
url='http://127.0.0.1:5199'
opener=build_opener(ProxyHandler({}))
def available():
    try:
        with opener.open(url+'/api/state',timeout=1) as f:
            j=json.load(f)
            return j.get('app')=='rod-sam3' and not j.get('test',True)
    except Exception:
        return False

if __name__=='__main__':
    if not available():
        with socket.socket() as s:
            s.settimeout(.6)
            if s.connect_ex(('127.0.0.1',5199))==0:sys.exit('5199 已被其他程序使用，未停止任何服务。')
        p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(here/'server.py')],cwd=here)
        print('SAM3 点选工作台启动中，按 Ctrl+C 或使用 stop_sam3.bat 停止。',flush=True)
        for _ in range(80):
            if available():break
            if p.poll() is not None:sys.exit('启动失败，请查看上方输出。')
            time.sleep(.4)
        else:sys.exit('工作台仍在启动，请稍后检查 5199。')
    else:p=None
    print(url+'/?frame=0501')
    webbrowser.open(url+'/?frame=0501')
    if p:
        try:p.wait()
        except KeyboardInterrupt:pass
