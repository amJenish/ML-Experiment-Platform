from fastapi import FastAPI
from app.routes.experiments import router as experiments_router

app = FastAPI()
app.include_router(experiments_router, prefix="/experiments", tags=["experiments"])

@app.get("/")
def root():
    return {"status": "running"}
