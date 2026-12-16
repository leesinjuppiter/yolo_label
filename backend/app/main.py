from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from app.api.error_handlers import register_error_handlers
from app.api.routers.datasets import router, file_router
from app.api.routers.sam3 import router as sam3_router, dataset_router as paired_router
from app.dataset.sam3.inference import SAM3
from app.core.config import Settings
from app.core.database import Database
from app.core.migrations import upgrade_database
from app.core.storage import Storage


def create_app(settings=None, *, run_migrations=True):
    resolved = settings or Settings.from_env()
    resolved.ensure_directories()
    database = Database(resolved.database_url)
    storage = Storage(resolved.data_dir, resolved.import_root)
    @asynccontextmanager
    async def lifespan(app):
        if run_migrations:
            upgrade_database(resolved.project_root / "backend", resolved.database_url)
        yield
        database.dispose()
    app = FastAPI(title="煤流邻域精细标注平台", version="1.0", lifespan=lifespan)
    app.state.settings, app.state.database, app.state.storage = resolved, database, storage
    app.state.sam3 = SAM3(resolved.project_root)
    app.add_middleware(CORSMiddleware, allow_origins=list(resolved.cors_origins), allow_methods=["*"], allow_headers=["*"])
    register_error_handlers(app)
    app.include_router(router, prefix="/api")
    app.include_router(file_router, prefix="/api")
    app.include_router(sam3_router, prefix="/api")
    app.include_router(paired_router, prefix="/api")
    @app.get("/api/health")
    def health(): return {"status": "ok"}
    @app.get("/api/system")
    def system():
        enabled = app.state.sam3.configured
        return {"name": "煤流邻域精细标注平台", "edition": "standalone", "version": "1.0",
                "task_types": ["obb","segment"], "sam": {"enabled":enabled,"model_configured":enabled,
                "box_prompt_available":enabled,"point_prompt_available":enabled,"box_backend":"sam3",
                "state":app.state.sam3.state}}
    @app.get("/{path:path}")
    def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "API not found")
        root = (resolved.project_root / "frontend" / "dist").resolve()
        # A live upgrade can coexist with the older exploration server serving dist/.
        # A regular Vite rebuild replaces dist/ and needs no separate deployment.
        if resolved.port == 5190 and (root / 'integrated' / 'index.html').is_file():
            root = (root / 'integrated').resolve()
        file = (root / path).resolve()
        if not file.is_relative_to(root): raise HTTPException(404)
        if file.is_file(): return FileResponse(file)
        if (root / "index.html").is_file(): return FileResponse(root / "index.html")
        raise HTTPException(404, "Build frontend first")
    return app

app = create_app()
