"""Local SQLite inspection history. No images or image bytes are persisted."""
import csv,io,os,sqlite3
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from .config import ARTIFACTS

def enabled():
    return os.getenv("SURFACELENS_HISTORY","1")=="1"

def database_path():
    return Path(os.getenv("SURFACELENS_HISTORY_DB",str(ARTIFACTS/"inspection_history.sqlite3")))

def connect():
    path=database_path();path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(path,timeout=15)
    con.row_factory=sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS inspections (
        id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
        filename TEXT NOT NULL, model TEXT NOT NULL, model_version TEXT NOT NULL,
        predicted_class TEXT NOT NULL, confidence REAL NOT NULL,
        low_confidence INTEGER NOT NULL, inference_ms REAL NOT NULL
    )""")
    return con

def record(filename,result):
    if not enabled():return
    filename=Path(filename.replace("\\","/")).name[:160] or "image"
    with connect() as con:
        con.execute("INSERT INTO inspections (timestamp,filename,model,model_version,predicted_class,confidence,low_confidence,inference_ms) VALUES (?,?,?,?,?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"),filename,result["model"],result["model_version"],
                     result["predicted_class"],result["confidence"],int(result["low_confidence"]),result["inference_ms"]))

def inspections(limit=100):
    if not enabled():return []
    with connect() as con:
        return [dict(row) for row in con.execute("SELECT * FROM inspections ORDER BY id DESC LIMIT ?",(limit,))]

def stats():
    if not enabled():return {"enabled":False,"total":0,"low_confidence":0,"distribution":{}}
    with connect() as con:
        row=con.execute("SELECT COUNT(*) AS total, COALESCE(SUM(low_confidence),0) AS low_confidence FROM inspections").fetchone()
        distribution={r["predicted_class"]:r["n"] for r in con.execute("SELECT predicted_class, COUNT(*) AS n FROM inspections GROUP BY predicted_class")}
    return {"enabled":True,**dict(row),"distribution":distribution}

def clear():
    if enabled():
        with connect() as con:con.execute("DELETE FROM inspections")

def csv_report():
    out=io.StringIO()
    fields=["id","timestamp","filename","model","model_version","predicted_class","confidence","low_confidence","inference_ms"]
    w=csv.DictWriter(out,fieldnames=fields);w.writeheader()
    if not enabled():return out.getvalue()
    with connect() as con:
        for row in con.execute("SELECT * FROM inspections ORDER BY id DESC"):
            d=dict(row)
            if d["filename"].lstrip().startswith(("=","+","-","@")):d["filename"]="'"+d["filename"]
            w.writerow(d)
    return out.getvalue()
