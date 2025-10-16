import pandas as pd
import json
import os

def export_json(obj, filename):
    with open(filename, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"saved: {filename}")

def export_csv(df, filename):
    df.to_csv(filename, index=False)
    print(f"saved: {filename} ({len(df)} rows)")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def export_full_package(df, summary, outdir="outputs"):
    ensure_dir(outdir)
    export_csv(df, os.path.join(outdir, "channel_data.csv"))
    export_json(summary, os.path.join(outdir, "summary.json"))