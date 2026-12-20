"""Поиск соседей и признаки пары «запрос — объявление»."""

import numpy as np
from scipy.sparse import csr_matrix

DAY = 86400


def top(scores, n):
    if len(scores) <= n:
        return np.arange(len(scores))
    return np.argpartition(-scores, n - 1)[:n]


def recommend(events, catalog, requests, cutoff, pref, moved):
    """Возвращает покупателя, опорную карточку, кандидатов, их признаки и цели."""

    users, ids, locations, times, types = events
    past = times < cutoff
    if requests is None:
        # Последний просмотр за 6 часов и первые сообщения в следующие сутки.
        future = (~past) & (times < cutoff + DAY) & (types == 2)
        recent = past & (times >= cutoff - 21600) & (types == 0)
        # Отбор запросов с целями нужен только для исторической оценки.
        recent &= np.isin(users, users[future])
        if not recent.any():
            return
        pos = np.flatnonzero(recent)
        pos = pos[np.lexsort((ids[pos], -times[pos], users[pos]))]
        buyers, first = np.unique(users[pos], return_index=True)
        anchors = ids[pos[first]]
        order = np.flatnonzero(past)
        order = order[np.argsort(-times[order], kind="stable")]
        items, first = np.unique(ids[order], return_index=True)
        locations_by_item = locations[order[first]]
    else:
        buyers, anchors = requests
        items, locations_by_item = catalog
        order = np.argsort(items)
        items, locations_by_item = items[order], locations_by_item[order]
        past &= np.isin(ids, items)
    idx = np.searchsorted(pref["u"], buyers).clip(max=len(pref["u"]) - 1)
    home = pref["city"][idx]
    share = np.where(pref["u"][idx] == buyers, pref["share"][idx], 0)
    n = len(items)

    # В разреженных матрицах вместо исходных ID используем индексы с нуля.
    anchor_idx = np.searchsorted(items, anchors)
    people, event_user = np.unique(np.r_[users[past], buyers], return_inverse=True)
    rows = event_user[-len(buyers) :]
    event_user = event_user[: -len(buyers)]
    item_idx = np.searchsorted(items, ids[past])
    age = (cutoff - times[past]) / DAY
    event_type = types[past]
    shape = (len(people), n)

    # Группируем события одной пары и запоминаем порядок действий покупателя.
    key = event_user * n + item_idx
    pairs, inverse = np.unique(key, return_inverse=True)
    pair_user, pair_item = np.divmod(pairs, n)

    def matrix(data):
        # У всех матриц одинаковый порядок пар, включая явные нули.
        # Это позволяет обращаться к истории покупателя одним срезом.
        return csr_matrix((np.asarray(data, "f"), (pair_user, pair_item)), shape=shape)

    def counts(mask):
        return matrix(np.bincount(inverse[mask], minlength=len(pairs)))

    views = counts(event_type == 0)
    fav = counts(event_type == 1)
    msg = counts(event_type == 2)
    latest = np.full(len(pairs), 100.0, "f")
    earliest = np.zeros(len(pairs), "f")
    np.minimum.at(latest, inverse, age)
    np.maximum.at(earliest, inverse, age)
    last = matrix(latest)
    seen = matrix(np.ones(len(pairs), "f"))
    # Пауза до следующего действия в группе ограничена пятью минутами.
    order = np.lexsort((item_idx, age, event_user))
    gap = np.zeros(len(item_idx), "f")
    x, y = order[1:], order[:-1]
    gap[x] = np.where(event_user[x] == event_user[y], np.minimum((age[x] - age[y]) * DAY, 300), 0)
    dwell = np.zeros(len(pairs), "f")
    np.maximum.at(dwell, inverse, gap * (event_type == 0))
    delay = matrix(dwell)
    span_days = matrix(earliest - latest)
    # Переход на соседнюю карточку в течение пяти минут.
    step = (event_user[x] == event_user[y]) & (item_idx[x] != item_idx[y]) & (age[x] - age[y] < 300 / DAY)
    forward = csr_matrix((np.ones(step.sum(), "f"), (item_idx[x[step]], item_idx[y[step]])), shape=(n, n))
    backward = forward.T.tocsr()
    del key, inverse, gap, order, x, y, earliest, dwell, step
    audience_size = np.bincount(seen.indices, minlength=n)

    def count(mask):
        return np.bincount(item_idx[mask], minlength=n)

    contacts = count(event_type == 2)
    favorites = count(event_type == 1)
    day = count(age <= 1)
    two_hours = count(age <= 1 / 12)
    week = count(age <= 7)
    new_msg = count((event_type == 2) & (age <= 2))
    newest = np.full(n, 100.0)
    oldest = np.zeros(n)
    np.minimum.at(newest, item_idx, age)
    np.maximum.at(oldest, item_idx, age)
    rate = (contacts + 1) / (audience_size + 20)
    pop = (day + 3 * two_hours + 0.12 * week + 5 * new_msg + 0.2 * contacts + 0.1) * rate**0.45
    popular = top(pop, 100)
    local = {}
    if catalog is None:
        truth = {x: set() for x in buyers}
        for x, y in zip(users[future], ids[future]):
            if x in truth:
                truth[x].add(y)
    # Для поиска соседей используем общий интерес и короткие сессии.
    degree = np.diff(seen.indptr)
    strength = 1 + 0.6 * fav.data + msg.data + 0.25 * np.log1p(views.data)
    # Слишком длинные истории дают много слабых связей и замедляют умножение.
    graph = matrix(
        strength
        * np.exp(-latest / 15)
        * (degree[pair_user] + 3.0) ** (-0.42)
        * (degree[pair_user] <= 350)
    )
    graph.eliminate_zeros()
    graph_transpose = graph.T.tocsr()
    profile = matrix(strength * np.exp(-latest / 1.5))[rows]
    profile = profile + csr_matrix(
        (np.full(len(rows), 2, "f"), (np.arange(len(rows)), anchor_idx)), shape=profile.shape
    )
    anchor_age = last[rows, anchor_idx].A1
    # Для каждого покупателя разрыв более 30 минут начинает новую сессию.
    order = np.lexsort((latest, pair_user))
    session_id = np.empty(len(pair_user), np.int32)
    if len(order):
        session_id[order] = np.cumsum(
            np.r_[False, (np.diff(pair_user[order]) != 0) | (np.diff(latest[order]) > 1 / 48)]
        )
    lengths = np.bincount(session_id)
    session_weight = strength / (lengths[session_id] + 2) ** 0.38 * (lengths[session_id] <= 120)
    sessions = csr_matrix((session_weight.astype("f"), (session_id, pair_item)), shape=(len(lengths), n))
    sessions.eliminate_zeros()
    session_transpose = sessions.T.tocsr()
    del session_id, session_weight, lengths, order
    _, city_index = np.unique(locations_by_item, return_inverse=True)
    cities = csr_matrix(
        (strength * np.exp(-latest / 3), (pair_user, city_index[pair_item])),
        shape=(len(people), city_index.max() + 1),
    )
    activity = np.bincount(pair_user, weights=strength * np.exp(-latest / 3))
    recent_count = np.bincount(pair_user[latest <= 0.25], minlength=len(people))
    half_hour = count(age <= 1 / 48)
    recent_contacts = count((event_type == 2) & (age <= 0.25))
    interest = count((event_type == 1) & (age <= 1))
    pace = (half_hour * 3 + two_hours + day * 0.15 + 1) / (week + 5)
    hot = (1 + two_hours + day * 0.25 + 4 * recent_contacts + interest) * rate**0.65
    popular = np.union1d(popular, top(hot, 80))
    # Сходство покупателей: совпадения по редким объявлениям важнее.
    norm = np.sqrt(np.bincount(pair_user, weights=strength**2, minlength=len(people)) + 3)
    audience = matrix(strength / norm[pair_user] * (degree[pair_user] <= 250))
    audience.eliminate_zeros()
    weighted_profiles = audience[rows].multiply((audience_size + 5.0) ** (-0.35)).tocsr().astype("f")
    audience_t = audience.T.tocsr()
    reach = matrix(np.exp(-latest / 7) * (1 + fav.data + 3 * msg.data))
    contacts_only = msg.copy()
    contacts_only.eliminate_zeros()
    recent_buyers = np.bincount(pair_item[latest <= 0.25], minlength=n)
    prev = count((age > 0.25) & (age <= 0.5))
    today_msg = count((event_type == 2) & (age <= 1))
    demand = (today_msg + 0.2 * interest + 0.5) / (day + 8)
    mean_age = np.bincount(pair_item, weights=latest, minlength=n) / np.maximum(audience_size, 1)
    sent = np.bincount(event_user[event_type == 2], minlength=len(people))
    touched = np.bincount(event_user[event_type == 1], minlength=len(people))
    # Объявления с недавними обращениями в пересчёте на аудиторию.
    momentum = (recent_buyers + 0.5 * two_hours + 0.1 * day) * demand**0.65

    def select_candidates(start, stop, sim, close, by_peers, scores):
        """Объединяем источники, исключаем запрещённые карточки и отбираем сотню."""
        empty = []
        parts = []
        for j in range(start, stop):
            r, anchor, buyer = rows[j], anchor_idx[j], buyers[j]
            sl = slice(last.indptr[r], last.indptr[r + 1])
            hist = last.indices[sl]
            blocked = np.unique(np.r_[anchor, hist[msg.data[sl] > 0]])
            if catalog is not None and buyer in moved:
                other = np.array(list(moved[buyer]))
                idx = np.searchsorted(items, other)
                blocked = np.r_[blocked, idx[items[np.minimum(idx, n - 1)] == other]]
            if catalog is None:
                relevant = np.array(list(truth[buyer]))
                # Даже если карточка ещё не появлялась в логе, она входит в знаменатель.
                target = np.setdiff1d(relevant, items[blocked])
                if not len(target):
                    continue
            city = locations_by_item[anchor]
            for place in (city, home[j]):
                if place not in local:
                    pool = np.flatnonzero(locations_by_item == place)
                    local[place] = pool[top(momentum[pool], 80)]
            row = j - start
            span = slice(sim.indptr[row], sim.indptr[row + 1])
            neighbors = sim.indices[span]
            weights = sim.data[span]
            near = slice(close.indptr[row], close.indptr[row + 1])
            nearby = close.indices[near]
            affinity = close.data[near]
            # Временные массивы индексируются номером объявления внутри группы.
            scores[neighbors] = weights / (audience_size[neighbors] + 6) ** 0.4
            scores[nearby] += affinity / (audience_size[nearby] + 6) ** 0.4
            scores[hist] = 0
            scores[blocked] = 0
            best = max(scores[neighbors].max(initial=0), scores[nearby].max(initial=0), 1e-6)
            peers = slice(by_peers.indptr[row], by_peers.indptr[row + 1])
            suggested = by_peers.indices[peers]
            peer_score = by_peers.data[peers] / (audience_size[suggested] + 5) ** 0.25
            scores[suggested] += best * 0.65 * peer_score / (peer_score.max(initial=0) + 1e-10)
            trend = np.concatenate((popular, local[city], local[home[j]]))
            scores[trend] += best * (
                0.12 * hot[trend] / hot[trend].max()
                + 0.16 * momentum[trend] / (momentum[trend].max() + 0.01)
            )
            pool = np.unique(np.concatenate((hist, neighbors, nearby, trend, suggested)))
            if len(pool) < 10 + len(blocked):
                pool = np.arange(n)
            scores[pool] *= (
                1
                + 0.55 * (locations_by_item[pool] == city)
                + share[j] * (locations_by_item[pool] == home[j])
            )
            scores[hist] += best * (3 * np.exp(-last.data[sl] / 2) + fav.data[sl] + 0.1 * views.data[sl])
            scores[blocked] = -1
            chosen = pool[top(scores[pool], 100)]
            chosen = chosen[scores[chosen] >= 0]
            scores[blocked] = 0
            scores[pool] = 0
            if len(chosen) < 10:
                chosen = np.setdiff1d(np.arange(n), blocked)[:100]
            if not len(chosen):
                empty.append((buyer, items[anchor], [], None, target if catalog is None else None))
                continue
            parts.append((j, chosen, target if catalog is None else None))
        return parts, empty

    def batch_features(parts, start, sim, direct, close, by_peers, messages, self_weight):
        """Считаем признаки векторно и возвращаем отдельную матрицу для каждого запроса."""
        query_idx = np.repeat(
            [j for j, _, _ in parts],
            [len(ids) for _, ids, _ in parts],
        )
        candidate = np.concatenate([ids for _, ids, _ in parts])
        user_idx = rows[query_idx]
        view_count = views[user_idx, candidate].A1
        favorite_count = fav[user_idx, candidate].A1
        ago = last[user_idx, candidate].A1
        profile_score = sim[query_idx - start, candidate].A1
        anchor_score = direct[query_idx - start, candidate].A1
        near = close[query_idx - start, candidate].A1
        external = np.maximum(
            0, profile_score - self_weight[query_idx - start] * graph[user_idx, candidate].A1
        )
        city_weight = cities[user_idx, city_index[candidate]].A1
        peers = by_peers[query_idx - start, candidate].A1
        to_c = forward[anchor_idx[query_idx], candidate].A1
        from_c = backward[anchor_idx[query_idx], candidate].A1
        # Порядок столбцов фиксирован при обучении и используется в ranking.features.
        X = np.column_stack(
            [
                view_count,
                favorite_count,
                ago,
                locations_by_item[candidate] == locations_by_item[anchor_idx[query_idx]],
                degree[user_idx],
                audience_size[anchor_idx[query_idx]],
                audience_size[candidate],
                favorites[candidate],
                contacts[candidate],
                rate[candidate],
                day[candidate],
                two_hours[candidate],
                week[candidate],
                new_msg[candidate],
                newest[candidate],
                oldest[candidate],
                pop[candidate],
                profile_score,
                anchor_score,
                profile_score / (audience_size[candidate] + 5) ** 0.5,
                anchor_score / (audience_size[candidate] + 5) ** 0.5,
                day[candidate] / (week[candidate] + 1),
                favorites[candidate] / (audience_size[candidate] + 5),
                delay[user_idx, candidate].A1,
                span_days[user_idx, candidate].A1,
                anchor_age[query_idx],
                ago - anchor_age[query_idx],
                (ago - anchor_age[query_idx]) * DAY < 1800,
                recent_count[user_idx],
                city_weight,
                city_weight / (activity[user_idx] + 0.01),
                near,
                near / (audience_size[candidate] + 5) ** 0.5,
                external,
                external / (audience_size[candidate] + 5) ** 0.5,
                half_hour[candidate],
                recent_contacts[candidate],
                interest[candidate],
                pace[candidate],
                hot[candidate],
                (new_msg[candidate] + 0.5) / (week[candidate] + 10),
                (contacts[candidate] + 0.3) / (favorites[candidate] + 4),
                newest[candidate] - ago,
                view_count / (degree[user_idx] + 1),
                audience_size[candidate] / (audience_size[anchor_idx[query_idx]] + 1),
                oldest[candidate] - oldest[anchor_idx[query_idx]],
                # Совпадения интересов и переходы между объявлениями.
                peers,
                peers / (audience_size[candidate] + 3) ** 0.5,
                messages[query_idx - start, candidate].A1,
                to_c,
                from_c,
                (to_c + from_c) / (audience_size[candidate] + 3) ** 0.5,
                # Локация и темп набора аудитории.
                share[query_idx],
                home[query_idx] == locations_by_item[candidate],
                home[query_idx] == locations_by_item[anchor_idx[query_idx]],
                recent_buyers[candidate],
                (recent_buyers[candidate] + 1) / (prev[candidate] + 2),
                demand[candidate],
                momentum[candidate],
                today_msg[candidate],
                mean_age[candidate],
                (half_hour[candidate] + 1) / (two_hours[candidate] + 3),
                sent[user_idx],
                touched[user_idx],
                favorite_count / (touched[user_idx] + 1),
                audience_size[candidate] / (oldest[candidate] + 0.25),
                (contacts[candidate] + 1) / (oldest[candidate] + 0.5),
                two_hours[candidate] / (day[candidate] + 2),
                (interest[candidate] + 1) / (day[candidate] + 8),
                np.log1p(n) * np.ones(len(candidate)),
            ]
        ).astype("f")
        offset = 0
        for j, chosen, target in parts:
            yield buyers[j], items[anchor_idx[j]], items[chosen], X[offset : offset + len(chosen)], target
            offset += len(chosen)

    # Считаем сходство небольшими блоками без полной матрицы товар × товар.
    for start in range(0, len(rows), 128):
        stop = min(start + 128, len(rows))
        batch_profiles = profile[start:stop]
        # Сохраняем вклад самого покупателя, чтобы вычесть его в признаке external.
        matches = batch_profiles @ graph_transpose
        self_weight = matches[np.arange(stop - start), rows[start:stop]].A1
        sim = matches @ graph
        direct = graph_transpose[anchor_idx[start:stop]] @ graph
        close = session_transpose[anchor_idx[start:stop]] @ sessions
        similar = weighted_profiles[start:stop] @ audience_t
        owner = np.repeat(rows[start:stop], np.diff(similar.indptr))
        similar.data[similar.indices == owner] = 0
        similar.data **= 2
        similar.eliminate_zeros()
        by_peers = similar @ reach
        messages = similar @ contacts_only
        # Массив переиспользуется внутри пакета. После каждого запроса обнуляем
        # только позиции, в которые записывались оценки.
        scores = np.zeros(n, "f")
        parts, empty = select_candidates(start, stop, sim, close, by_peers, scores)
        yield from empty
        if not parts:
            continue
        yield from batch_features(parts, start, sim, direct, close, by_peers, messages, self_weight)

