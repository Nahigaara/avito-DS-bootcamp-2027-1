"""Разбиение Parquet на блоки и проверка готовой выдачи."""

from pathlib import Path
import numpy as np


def sql_path(directory):
    """Экранируем апостроф в имени временной папки для запросов COPY."""
    return Path(directory).as_posix().replace("'", "''")


def prepare(db, root, directory):
    """Каждая пара микрокатегории и региона целиком попадает в один блок."""
    folder = sql_path(directory)

    sql = db.execute
    sql("set threads=5; set memory_limit='1800MB'; set preserve_insertion_order=false")
    for name in ["catalog", "history", "requests", "requests_extra"]:
        db.read_parquet(str(root / (name + ".parquet"))).create_view(name)

    sql(
        """create temp table groups_map as
           select *, (row_number() over(order by microcat_id,region_id))::int g
           from (select distinct microcat_id,region_id from catalog)"""
    )
    join = " join groups_map using(microcat_id,region_id)"
    sql(
        f"""copy (select g, user_id::int u, item_id::int i, location_id::int l,
                (event_time_offset_us // 1000000)::int t,
                case event_type when 'view' then 0 when 'favorite' then 1
                when 'first_text_message' then 2 end::tinyint e, g%128 b
                from history {join}) to '{folder}/blocks' (format parquet, partition_by(b))"""
    )
    print("blocks ready", flush=True)
    sql(
        f"""copy (select g,item_id::int i,location_id::int l,g%128 b from catalog {join})
                to '{folder}/items' (format parquet, partition_by(b))"""
    )
    sql(
        f"""create temp table test as select g,user_id::int u,item_id::int i
            from requests_extra join catalog on item_id=anchor_item_id {join}"""
    )
    sql(
        """create temp table moved as select user_id::int u,item_id::int i,
           (event_time_offset_us // 1000000)::int t from history h join catalog c using(item_id)
           where event_type='first_text_message' and
           (h.microcat_id!=c.microcat_id or h.region_id!=c.region_id)"""
    )
    print("catalog ready", flush=True)

    sql(
        f"""copy (select user_id::int u,location_id::int l,(-event_time_offset_us-1)//86400000000 d,
     count(*)::int v,countif(event_type='first_text_message')::int m
     from history where event_time_offset_us>=-604800000000 group by all) to '{folder}/geo.parquet' (format parquet)"""
    )

    moved = {}
    for user, item in sql("select u,i from moved").fetchall():
        moved.setdefault(user, set()).add(item)

    return moved


def preferred(db, directory, day):
    folder = sql_path(directory)
    sql = db.execute
    # На каждом срезе используем четыре полных дня по всем микрокатегориям.
    return sql(
        f"""with counts as (
        select u,l,sum((v+5*m)*pow(0.65,d-{day})) w from '{folder}/geo.parquet'
        where d between {day} and {day+3} group by u,l)
        select u, first(l order by w desc,l) city,max(w)/sum(w) share
        from counts group by u order by u"""
    ).fetchnumpy()


def grouped(db, query):
    """Разбиваем отсортированные столбцы на группы без копирования массивов."""
    sql = db.execute
    data = sql(query + " order by g").fetchnumpy()
    g = data.pop("g")
    keys, starts = np.unique(g, return_index=True)
    return {
        k: tuple(x[a:b] for x in data.values()) for k, a, b in zip(keys, starts, [*starts[1:], len(g)])
    }


def batches(db, directory, test):
    folder = sql_path(directory)
    for b in range(128):
        if b % 10 == 0:
            print("block", b, flush=True)
        h = grouped(db, f"select g,u,i,l,t,e from '{folder}/blocks/b={b}/*.parquet'")
        if test:
            catalog = grouped(db, f"select g,i,l from '{folder}/items/b={b}/*.parquet'")
            requests = grouped(db, f"from test where g%128={b}")
        for g, events in h.items():
            if test:
                if g in requests:
                    yield events, catalog[g], requests[g]
            else:
                yield events, None, None


def check(db, out):
    """Проверяем оба CSV по исходному каталогу, запросам и всем сообщениям."""
    sql = db.execute
    assert (out / "answer.csv").stat().st_size <= 5_000_000
    for suffix in ("", "_extra"):
        path = out / f"answer{suffix}.csv"
        with path.open(encoding="utf8") as stream:
            assert stream.readline() == "request_id,item_ids\n"
        db.read_csv(str(path), all_varchar=True).create_view("ans" + suffix)
        assert (
            sql(
                f"""select count(*) from (
              (select request_id from requests{suffix} except all select request_id from ans{suffix})
              union all
              (select request_id from ans{suffix} except all select request_id from requests{suffix}))"""
            ).fetchall()[0][0]
            == 0
        )
    assert not sql("from ans except from ans_extra").fetchall()
    sql(
        """create temp table lists as select request_id,user_id,anchor_item_id,
           coalesce(string_split(item_ids,' ')::int[],[]) ids
           from ans_extra join requests_extra using(request_id)"""
    )
    print(sql("select len(ids),count(*) from lists group by 1 order by 1").fetchall())
    assert not sql(
        """from lists where len(ids)>10 or len(ids)!=list_unique(ids)
                      or list_contains(ids,anchor_item_id) limit 1"""
    ).fetchall()
    sql(
        """create temp table rec as select user_id, microcat_id,region_id,unnest(ids) item_id
           from lists join catalog on item_id=anchor_item_id"""
    )
    assert not sql(
        """from rec anti join catalog using(item_id,microcat_id,region_id) limit 1"""
    ).fetchall()
    assert not sql(
        """from history semi join rec using(user_id,item_id)
                      where event_type='first_text_message' limit 1"""
    ).fetchall()
    # Укороченная выдача допустима, только если все остальные карточки исключены.
    short = sql("select count(*) from lists where len(ids)<10").fetchall()[0][0]
    if short:
        sql(
            """create temp table allowed as
               select request_id,user_id,c.item_id from lists q
               join catalog a on q.anchor_item_id=a.item_id
               join catalog c on a.region_id=c.region_id and a.microcat_id=c.microcat_id
               where len(ids)<10 and c.item_id!=q.anchor_item_id"""
        )
        assert not sql(
            """select request_id,item_id from allowed anti join
                (select user_id,item_id from history where event_type='first_text_message')
                using(user_id,item_id)
                except select request_id,unnest(ids) from lists where len(ids)<10"""
        ).fetchall()
    print("OK")
