import json
import numpy as np
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.pipeline.column_mapping import ColumnMapping

names = json.load(open("../lab-02-fastapi-docker/schema.json"))


def read(key):
    return pd.DataFrame(np.load(key + ".npy"), columns=names)


for key in ["control", "normal", "current"]:
    if key == "control":
        ref, cur = read("normal")[:500], read("normal")[500:]
    else:
        ref, cur = read("reference"), read(key)
    report = Report(metrics=[
        DataDriftPreset(stattest="ks", stattest_threshold=.05)])
    report.run(reference_data=ref, current_data=cur,
               column_mapping=ColumnMapping(numerical_features=names))
    result = report.as_dict()["metrics"][0]["result"]
    share = result["share_of_drifted_columns"]
    print(key, "KS p < 0.05:", result["number_of_drifted_columns"],
          "/", len(names), f"({share:.2%})")
    if share >= .50:
        print("ALERT: drift at or above 50%. Check input pipeline.")
    if key == "control":
        continue
    report.save_html("data_drift_report.html" if key == "current"
                     else "normal.html")
