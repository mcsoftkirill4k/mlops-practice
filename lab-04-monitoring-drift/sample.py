import json
import duckdb
import numpy as np
import onnxruntime as ort

names = json.load(open('../lab-02-fastapi-docker/schema.json'))
m = ort.InferenceSession('../lab-02-fastapi-docker/ranker.onnx')
for src, dst in [('selection', 'reference'), ('audit', 'current')]:
    data = duckdb.sql("select " + ",".join(names) +
        f" from '../lab-01-mlflow-dvc/data/eval/{src}.parquet' limit 10000").fetchall()
    x = np.asarray(data, dtype=np.float32)
    x = x[np.isfinite(x).all(axis=1)]
    x = x[np.random.default_rng(42).permutation(len(x))[:1000]]
    if dst == 'current':
        np.save('normal.npy', x)
        x[:, :] = np.quantile(x, .99, axis=0)
    np.save(dst+'.npy', x)
    for a in [np.load('normal.npy'),x] if dst=='current' else [x]:
        y = m.run(None, {m.get_inputs()[0].name:a})[0].ravel()
        print(len(y),np.quantile(y,[0,.25,.5,.75,1]),np.histogram(y,[-np.inf,-1,0,np.inf])[0])
