import argparse
import pickle

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import paths
from baselines.rfscore import data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    train = data.load("train")
    x = np.array([sum(table.values(), np.zeros(36)) for _, table, _ in train.values()])
    y = np.array([label for label, _, _ in train.values()])
    forest = RandomForestRegressor(n_estimators=500, max_features=5, min_samples_split=6, n_jobs=-1,
                                   random_state=args.seed).fit(x, y)
    with open(paths.WORK / "rfscore" / f"RF-Score_seed{args.seed}.pkl", "wb") as f:
        pickle.dump(forest, f)
