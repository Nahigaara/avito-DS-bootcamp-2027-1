"""Временные срезы, обучение LambdaRank и оценка ранжирования."""

import lightgbm as lgb
import numpy as np

from candidates import DAY, recommend
from dataset import batches, preferred


def samples(db, directory):
    geo = {}
    for day in (1, 2, 3):
        geo[day] = preferred(db, directory, day)
    for events, _, _ in batches(db, directory, False):
        for day in (3, 2, 1):
            for _, _, ids, X, target in recommend(events, None, None, -day * DAY, geo[day], {}):
                yield day, X, np.isin(ids, target), len(target)
    geo.clear()


def features(x, extra=True):
    """Добавляем относительные признаки внутри одного запроса."""
    # Личные действия, спрос, сходство, локация, сессии, соседи и переходы.
    signals = x[:, [0, 1, 16, 19, 20, 29, 32, 34, 47, 51, 58]]
    scale = signals / (signals.max(axis=0) + 1e-8)
    if not extra:
        return np.column_stack((x, scale))
    # Ранг с одинаковой оценкой для совпадающих значений.
    values = np.column_stack((signals, x[:, 23], x[:, 9], x[:, 65], x[:, 11], x[:, 14] * -1))
    ranks = np.empty_like(values)
    for col, dst in zip(values.T, ranks.T):
        dst[:] = len(x) - np.searchsorted(np.sort(col), col, side="right")
    seen = (x[:, 0] + x[:, 1]) > 0
    age = x[:, 2]
    position = np.searchsorted(np.sort(age[seen]), age)
    # Отделяем интерес других пользователей от действий самого покупателя.
    others = x[:, 6] - seen
    other_fav = x[:, 7] - x[:, 1]
    return np.column_stack(
        (
            x,
            scale,
            ranks,
            position,
            seen.sum() - seen.astype("i"),
            age - age[seen].min(initial=100),
            others,
            other_fav,
            (x[:, 8] + 0.2) / (others + 4),
            x[:, 0] / (x[:, 0].sum() + 1),
            (x[:, 1] + x[:, 0]) / (x[:, 1] + x[:, 0] + others + 1),
            x[:, 23] / (x[:, 23].sum() + 1),
            x[:, 2] / (x[:, 25] + 1e-5),
        )
    ).astype("f")


def fit(records, mode):
    """Порядок строк внутри запроса сохраняется при отборе отрицательных примеров."""
    rng = np.random.default_rng(42)
    feature_blocks, labels, group_sizes = [], [], []
    for x, y, t in records:
        if not y.any():
            continue
        # Одинаковая случайная выборка для всех моделей. В hard добавляем просмотренные карточки.
        take = (rng.random(len(y)) < 0.24) | y
        if mode == "hard":
            take |= (x[:, 0] + x[:, 1]) > 0
        feature_blocks.append(features(x, mode != "old")[take])
        labels.append(y[take])
        group_sizes.append(int(take.sum()))
    params = dict(
        objective="lambdarank",
        lambdarank_truncation_level=10,
        num_leaves=19,
        min_data_in_leaf=70,
        learning_rate=0.065,
        num_threads=4,
        verbosity=-1,
        seed=42,
        lambda_l2=2,
    )
    if mode == "smooth":
        params.update(num_leaves=9, lambda_l2=4, lambdarank_truncation_level=13)
    data = lgb.Dataset(np.vstack(feature_blocks), label=np.concatenate(labels), group=group_sizes)
    del feature_blocks, labels
    return lgb.train(params, data, 110)


MODES = ("old", "new", "hard", "smooth")


def score(models, x):
    # Для базовой модели берём первые 81 признак, для остальных все 107.
    return np.mean([m.predict(x[:, : m.num_feature()], num_threads=4) for m in models], axis=0)


def evaluate(models, validation):
    # В знаменателе учитываем все цели, даже если они не попали в сотню.
    discount = 1 / np.log2(np.arange(2, 12))
    metrics = []
    for start in range(0, len(validation), 400):
        batch = validation[start : start + 400]
        x = np.vstack([features(X) for X, y, total in batch if X is not None])
        original = models[0].predict(x[:, : models[0].num_feature()], num_threads=4)
        scores = score(models, x)
        pos = 0
        for X, y, total in batch:

            def ndcg(s):
                if X is None:
                    return 0.0
                hit = y[np.argsort(-s[pos : pos + len(y)], kind="stable")[:10]]
                return hit @ discount[: len(hit)] / discount[:total].sum()

            metrics.append([y.sum() / total, ndcg(original), ndcg(scores)])
            pos += len(y)
    print(len(validation), np.mean(metrics, axis=0), flush=True)


def train(db, directory):
    data = {1: [], 2: [], 3: []}
    for day, x, y, total in samples(db, directory):
        data[day].append((x.copy() if x is not None else None, y, total))
    print("Recall@100, NDCG@10 base, NDCG@10 ensemble")
    records = data[3]
    for day in (2, 1):
        evaluate([fit(records, m) for m in MODES], data[day])
        records.extend(data[day])
    return [fit(records, m) for m in MODES]
