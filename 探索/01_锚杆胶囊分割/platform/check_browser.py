"""Run the browser only on a disposable DB. The user-facing service has no test-copy endpoint."""
import asyncio
from pathlib import Path
import shutil
import tempfile
import uvicorn
from platform_common import HERE, DATA, SOURCE, PORT, read, sha
from serve import build_app
from export_review import export


async def test():
    before=sha(SOURCE),sha(DATA/"labels.db")
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        local=Path(work)/"copy"
        shutil.copytree(DATA,local)
        app=build_app(local,PORT)
        # Register an unambiguous marker before the frontend fallback.
        @app.get("/api/test-copy")
        def marker():
            return {"temporary":True}
        app.router.routes.insert(0,app.router.routes.pop())
        server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=PORT,access_log=False))
        serve=asyncio.create_task(server.serve())
        try:
            while not server.started:
                if serve.done():
                    raise RuntimeError("Could not start a temporary loopback test server")
                await asyncio.sleep(.1)
            proc=await asyncio.create_subprocess_exec("node",str(HERE/"check_browser.cjs"),cwd=HERE)
            assert await proc.wait()==0
            dest=export(local,local/"exports")
            assert list(read(dest/"reviewed.json"))==["0853"]
            assert len(read(dest/"reviewed.json")["0853"])==5
        finally:
            server.should_exit=True
            await serve
    assert before==(sha(SOURCE),sha(DATA/"labels.db"))
    print("PASS browser export, DB hashes unchanged, local test server stopped")


if __name__=="__main__":
    asyncio.run(test())
