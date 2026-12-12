"""Compare an unlabeled batch with the original training reference."""
import argparse
import json

import numpy as np
import pandas as pd

from creditlab.data import load_data, split_data
from creditlab.metrics import drift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', help='CSV with amount and duration columns; no personal identifiers')
    parser.add_argument('--simulate', action='store_true')
    args = parser.parse_args()
    df = load_data()
    tr, _, te = split_data(df)
    if args.simulate:
        batch = df.iloc[te][['amount', 'duration']].copy()
        batch['amount'] = batch.amount*1.6
        batch['duration'] = batch.duration*1.25
    elif args.input:
        batch = pd.read_csv(args.input)
    else:
        parser.error('Specify --input or --simulate')
    if len(batch) < 100:
        parser.error('At least 100 rows are required for this monitoring demo')
    for col in ('amount', 'duration'):
        values = pd.to_numeric(batch[col], errors='raise').to_numpy()
        if not np.isfinite(values).all() or (values <= 0).any():
            parser.error('Amounts and durations must be finite and positive')
    output = {}
    for col in ('amount', 'duration'):
        result = drift(df.iloc[tr][col].to_numpy(), batch[col].to_numpy())
        # Bonferroni alpha for two monitored features; PSI is a heuristic threshold.
        result['alert'] = result['psi'] > .2 or result['ks_p'] < .025
        output[col] = result
    output['action'] = 'Investigate batch/schema and subgroup outcomes. Do not retrain automatically.'
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
