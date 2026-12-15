"""Запуск эксперимента без интерфейса."""
import argparse
import json
from pathlib import Path
import pandas as pd
from model import fit, METHODS

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).parent/'data'/'real_100_ru.csv')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'results')
    parser.add_argument('--k', type=int, default=None)
    parser.add_argument('--method', choices=list(METHODS), default='lemma_lsa')
    args = parser.parse_args()
    result = fit(pd.read_csv(args.input, encoding='utf-8-sig', sep=None, engine='python'), args.k, args.method)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in [('articles', result.data), ('groups', result.groups), ('scores', result.scores)]:
        table.to_csv(args.out/f'{name}.csv', index=False, encoding='utf-8-sig')
    report = json.dumps(result.metrics, ensure_ascii=False, indent=2)
    (args.out/'metrics.json').write_text(report, encoding='utf-8')
    print(report)
