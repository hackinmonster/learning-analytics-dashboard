"""FastAPI application main module."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import yaml
from pathlib import Path
from .routes import mastery, difficulty, evaluation

config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)

app = FastAPI(
    title="Learning Analytics API",
    description="Production learning analytics system for mastery estimation and difficulty matching",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(mastery.router)
app.include_router(difficulty.router)
app.include_router(evaluation.router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Learning Analytics API",
        "version": "0.1.0",
        "endpoints": {
            "mastery": "/mastery",
            "difficulty": "/difficulty",
            "evaluation": "/evaluation"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}
