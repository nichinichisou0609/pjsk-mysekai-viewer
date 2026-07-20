import uvicorn
import setproctitle

from viewer.api import app, settings


if __name__ == "__main__":
    setproctitle.setproctitle("pjsk-mysekai-view")
    uvicorn.run(app, host=settings.host, port=settings.port)
