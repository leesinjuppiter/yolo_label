from fastapi import Request

def get_session(request: Request):
    yield from request.app.state.database.sessions()

def get_settings(request: Request):
    return request.app.state.settings

def get_storage(request: Request):
    return request.app.state.storage
