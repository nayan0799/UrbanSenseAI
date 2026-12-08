from datetime import datetime
import os
import sqlite3
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai.gps import gps_manager

ROOT = Path(__file__).resolve().parents[2]

# Match backend.main: local development uses the repository database;
# Vercel Preview uses disposable /tmp storage because its bundle is read-only.
DATA_ROOT = Path("/tmp/urbansense") if os.getenv("VERCEL") == "1" else ROOT
DB = DATA_ROOT / "database" / "smartbus.db"
DB.parent.mkdir(parents=True, exist_ok=True)


def update_bus_heartbeat(reading):
    now = datetime.now().astimezone().isoformat()

    with sqlite3.connect(DB) as connection:
        connection.execute(
            '''
            INSERT INTO buses (bus_id, latitude, longitude, last_seen, status)
            VALUES (?, ?, ?, ?, 'ACTIVE')
            ON CONFLICT(bus_id) DO UPDATE SET
                latitude=excluded.latitude,
                longitude=excluded.longitude,
                last_seen=excluded.last_seen,
                status='ACTIVE'
            ''',
            (
                reading["bus_id"],
                reading["latitude"],
                reading["longitude"],
                now
            )
        )


# ============================================================
# GPS ROUTER
# ============================================================

router = APIRouter(tags=["GPS"])


# ============================================================
# GPS REQUEST MODEL
# ============================================================

class GPSData(BaseModel):
    bus_id: str = Field(min_length=1)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accuracy: float = Field(ge=0)
    timestamp: datetime


# ============================================================
# RECEIVE GPS FROM ANDROID
# ============================================================

@router.post("/api/gps")
def receive_gps(data: GPSData):

    if data.timestamp.tzinfo is None:
        raise HTTPException(
            status_code=400,
            detail="GPS timestamp must include timezone"
        )

    try:
        reading = gps_manager.add_location(
            data.model_dump(mode="json")
        )

        update_bus_heartbeat(reading)

        return {
            "success": True,
            "message": "GPS received",
            "bus_id": reading["bus_id"],
            "latitude": reading["latitude"],
            "longitude": reading["longitude"],
            "accuracy": reading["accuracy"],
            "timestamp": reading["timestamp"]
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ============================================================
# GET LATEST GPS LOCATION
# ============================================================

@router.get("/api/gps/{bus_id}")
def latest_gps(bus_id: str):

    location = gps_manager.get_location(
        bus_id=bus_id,
        max_difference=10,
        max_accuracy=25
    )

    if not location:
        raise HTTPException(
            status_code=404,
            detail="GPS unavailable or GPS reading too old"
        )

    return location


# ============================================================
# GPS DEBUG ENDPOINT
# ============================================================

@router.get("/api/gps-debug/{bus_id}")
def debug_gps(bus_id: str):

    with gps_manager.lock:
        readings = [
            reading
            for reading in gps_manager.history
            if reading["bus_id"] == bus_id
        ]

    if not readings:
        return {
            "success": False,
            "bus_id": bus_id,
            "error": "No GPS readings stored",
            "stored_readings": 0,
            "server_time": time.time()
        }

    latest = max(
        readings,
        key=lambda reading: reading["timestamp"]
    )

    server_time = time.time()

    reading_age = server_time - latest["timestamp"]

    return {
        "success": True,
        "bus_id": bus_id,
        "stored_readings": len(readings),
        "latest_reading": latest,
        "server_time": server_time,
        "reading_age_seconds": round(reading_age, 3),
        "timestamp_difference": round(reading_age, 3),
        "accuracy_acceptable": latest["accuracy"] <= 25,
        "reading_fresh": 0 <= reading_age <= 15
    }
