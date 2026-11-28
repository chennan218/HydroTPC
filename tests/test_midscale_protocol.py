import importlib.util
import json
from pathlib import Path

import pandas as pd


ROOT=Path(__file__).resolve().parents[1]


def load_freezer():
    path=ROOT/"scripts/midscale/freeze_midscale_target.py"
    spec=importlib.util.spec_from_file_location("freeze_midscale_target",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_station_metadata_never_requires_value(tmp_path):
    rows=[]
    for station in ("201","202","203","204","205","206"):
        for year in range(2012,2016):
            for week in range(26):
                date=(pd.Timestamp(year=year,month=1,day=1)+pd.Timedelta(days=7*week)).strftime("%d/%m/%Y")
                for indicator in ("DO","CODMn","NH4N","pH"):
                    rows.append({"MonitoringLocationIdentifier":station,
                        "LongitudeMeasure_WGS84":110+int(station)/1000,
                        "LatitudeMeasure_WGS84":30,"MonitoringDate":date,
                        "IndicatorsName":indicator})
    weekly=tmp_path/"weekly.csv";pd.DataFrame(rows).to_csv(weekly,index=False)
    result=load_freezer().station_metadata(weekly,26)
    assert len(result)==6
    assert "Value" not in result.columns


def test_midscale_manifest_gate(tmp_path):
    from hydro_tpc.run import load_target_spec
    manifest={"status":"MIDSCALE_SIZE_PASS","target":"CN_HYBAS_4999999990",
        "target_npz_sha256":"a"*64,"candidate_count_2015":1200,"size_range":[300,3000],
        "history_review_status":"PASS","prelabel_freeze_sha256":"b"*64,
        "build_report_sha256":"c"*64}
    path=tmp_path/"manifest.json";path.write_text(json.dumps(manifest),encoding="utf-8")
    assert load_target_spec(path)["candidate_count_2015"]==1200
    manifest["candidate_count_2015"]=299
    path.write_text(json.dumps(manifest),encoding="utf-8")
    try: load_target_spec(path)
    except ValueError: pass
    else: raise AssertionError("out-of-range target accepted")
