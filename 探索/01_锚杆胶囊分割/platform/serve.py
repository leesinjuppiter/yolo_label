"""Loopback-only editor over the independent experiment database."""
import argparse
from contextlib import closing
import json
import os
import re
from platform_common import HERE, DATA, LABEL, OLD, NEW, PORT, readonly, db_url


def build_app(data, port):
    db=data/"labels.db"
    if not data.resolve().is_relative_to(HERE) or not db.is_file():
        raise FileNotFoundError("探索库缺失，禁止回退到正式库。")
    with closing(readonly(db)) as conn:
        if {row[0] for row in conn.execute("SELECT id FROM datasets")} != {OLD, NEW}:
            raise RuntimeError("仅允许探索数据集。")
    os.environ.update(LABEL_DATABASE_URL=db_url(db), LABEL_DATA_DIR=str(data),
                      LABEL_IMPORT_ROOT=str(data), LABEL_PORT=str(port))
    from app.main import create_app
    from fastapi.responses import JSONResponse, Response
    app=create_app(run_migrations=False)
    assert app.state.settings.database_url==db_url(db)
    assert app.state.storage.data_dir==data.resolve()
    # This pilot includes intersecting cross-boundary particles. The original
    # centre-only hint is misleading here. Keep the original bundle untouched.
    js={}
    for bundle in (LABEL/"frontend/dist/assets").glob("index-*.js"):
        text=bundle.read_text(encoding="utf-8")
        text=text.replace("颗粒中心在胶囊内即标，胶囊外不标；只标长边 ≥29 px（约 28~30 mm）、可见 ≥30%。",
                          "本次探索按原框相交纳入，跨界颗粒也要核对完整可见轮廓。")
        text=text.replace("OBB 任务仅编辑旋转框，历史裁边四点保持原样。","本组为只读参考，不能保存改动。")
        text=text.replace("分割任务仅编辑轮廓，框为只读参照。","先保存轮廓，再单独确认胶囊完成、勾选分割已复核并保存。框为只读参照。")
        js["/assets/"+bundle.name]=text

    @app.middleware("http")
    async def pilot_only(request, call_next):
        path=request.url.path
        if request.headers.get("host") not in {f"127.0.0.1:{port}",f"localhost:{port}"}:
            return JSONResponse({"detail":"仅限本机"},403)
        if request.method in {"GET","HEAD"}:
            if path in js:
                return Response(js[path],media_type="text/javascript")
            if "/export/" in path:
                return JSONResponse({"detail":"请使用探索目录 export.bat 导出"},403)
            return await call_next(request)
        if request.headers.get("origin") and request.headers["origin"] not in (
                f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            return JSONResponse({"detail":"仅限本机同源访问"},403)
        match=re.fullmatch(r"/api/datasets/([^/]+)/images/([^/]+)/(annotations|review)",path)
        if match:
            dataset,image,endpoint=match.groups()
            allowed=(request.method,endpoint) in {("PUT","annotations"),("PATCH","review")}
            if dataset==NEW and allowed and image.startswith(NEW+":"):
                return await call_next(request)
            # App automatically saves an elapsed time when leaving a frame.
            # In the reference dataset return its old state without mutating any rows.
            if dataset==OLD and request.method=="PATCH" and endpoint=="review":
                body=await request.json()
                if set(body.get("review",{}))=={"annotation_seconds"}:
                    with closing(readonly(db)) as conn:
                        row=conn.execute("SELECT review,version FROM image_items WHERE dataset_id=? AND id=?",
                                         (OLD,image)).fetchone()
                        if row:
                            return JSONResponse({"version":row["version"],"review":json.loads(row["review"])})
        return JSONResponse({"detail":"仅允许修改 SAM3 草稿和复核状态。原框及数据集管理只读。"},403)
    return app


if __name__=="__main__":
    import asyncio
    import uvicorn
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=PORT)
    args=parser.parse_args()
    if args.port==5190:
        parser.error("不得占用原标注服务端口")
    server=uvicorn.Server(uvicorn.Config(build_app(DATA,args.port),host="127.0.0.1",port=args.port,access_log=False))
    stop_file=HERE/f"stop-{args.port}.signal"
    def signal():
        return stop_file.read_bytes() if stop_file.exists() else b""
    async def run():
        start=signal()
        task=asyncio.create_task(server.serve())
        while not task.done():
            await asyncio.sleep(.5)
            if signal()!=start:
                server.should_exit=True
        await task
    asyncio.run(run())
