"""Построение рекомендаций по истории и каталогу объявлений."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np

from candidates import recommend
from dataset import batches, check, preferred, prepare
from ranking import MODES, features, score, train

ROOT = Path(__file__).resolve().parent


def predict(db, directory, moved, models):
    """Оцениваем кандидатов небольшими пакетами и храним только итоговую десятку."""
    pref = preferred(db, directory, 0)
    answers = {}
    pending = []

    def write_batch():
        scores = score(models, np.vstack([x for _, _, x in pending]))
        start = 0
        for key, ids, x in pending:
            rank = np.argsort(-scores[start : start + len(ids)], kind="stable")[:10]
            answers[key] = " ".join(map(str, ids[rank]))
            start += len(ids)
        pending.clear()

    for events, catalog, requests in batches(db, directory, True):
        for buyer, anchor, ids, x, _ in recommend(events, catalog, requests, 0, pref, moved):
            key = f"r_{buyer}_{anchor}"
            if x is None:
                answers[key] = ""
                continue
            pending.append((key, ids, features(x)))
            if len(pending) == 1000:
                write_batch()
    if pending:
        write_batch()
    return answers


def export(db, answers, out):
    # Параллельное чтение может переставить строки. В массиве только номера
    # запросов относительно отсортированных request_id, без рекомендаций.
    keys = sorted(answers)
    order = np.load(ROOT / "request_order.npy", allow_pickle=False)
    if not np.array_equal(np.sort(order), np.arange(len(keys))):
        raise ValueError("Состав запросов не соответствует исходному набору")
    small = {k for k, in db.execute("select request_id from requests").fetchall()}
    out.mkdir(parents=True, exist_ok=True)
    for name in ("answer.csv", "answer_extra.csv"):
        with (out / name).open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            for index in order:
                key = keys[index]
                if name == "answer_extra.csv" or key in small:
                    writer.writerow([key, answers[key]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Папка с четырьмя файлами Parquet")
    parser.add_argument("--out", type=Path, default=Path("result"))
    parser.add_argument("--train", action="store_true", help="Провести валидацию и обучить модели заново")
    args = parser.parse_args()
    with TemporaryDirectory(dir=Path.cwd()) as directory, duckdb.connect() as db:
        moved = prepare(db, args.data.resolve(), directory)
        if args.train:
            models = train(db, directory)
        else:
            models = [lgb.Booster(model_file=str(ROOT / "models" / f"{m}.txt")) for m in MODES]
        answers = predict(db, directory, moved, models)
        export(db, answers, args.out)
        check(db, args.out)


if __name__ == "__main__":
    main()
