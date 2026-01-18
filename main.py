from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from enum import Enum
from engine import RoadNetworkEngine
import json

engine = RoadNetworkEngine()

@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load_data()
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class TrafficMode(str, Enum):
    QUIET = "quiet"
    MODERATE = "moderate"
    PEAK = "peak"

class IsochroneRequest(BaseModel):
    lat: float
    lng: float
    minutes: int
    traffic: TrafficMode

class RouteRequest(BaseModel):
    start_lat: float
    start_lng: float
    end_lat: float
    end_lng: float

@app.post("/api/calculate")
async def calculate_isochrone(req: IsochroneRequest):
    factors = {TrafficMode.QUIET: 1.0, TrafficMode.MODERATE: 1.5, TrafficMode.PEAK: 2.5}
    res = engine.calculate_isochrone(req.lat, req.lng, req.minutes, factors[req.traffic])
    if "error" in res: return {"error": res["error"]}
    return res

@app.post("/api/route")
async def calculate_route(req: RouteRequest):
    try:
        route = engine.get_shortest_path(req.start_lat, req.start_lng, req.end_lat, req.end_lng)
        if not route:
            raise HTTPException(status_code=404, detail="Nie znaleziono trasy")
        return {"geometry": route}
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/boundary")
async def get_boundary():
    geojson_str = engine.get_city_boundary()
    if not geojson_str:
        raise HTTPException(status_code=404, detail="Brak danych granic")
    return json.loads(geojson_str)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)