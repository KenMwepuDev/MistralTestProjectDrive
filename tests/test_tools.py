"""Tests des outils de données de l'agent, appelés directement sans modèle."""

import json

import pytest

import main
from main import aggregate_by_group, describe_columns, filter_rows, load_csv, preview_rows


@pytest.fixture(autouse=True)
def clean_store():
    main._SESSION_DATASETS.clear()
    yield
    main._SESSION_DATASETS.clear()

SAMPLE_CSV = """region,produit,unites,prix_unitaire,date
Nord,Cahier,12,2.5,2024-01-05
Sud,Crayon,100,0.5,2024-01-06
Nord,Crayon,40,0.5,2024-01-07
Est,Cahier,7,2.5,2024-01-08
Sud,Cahier,25,2.5,2024-01-09
Ouest,Agenda,3,9.0,2024-01-10
"""


@pytest.fixture()
async def loaded():
    return await load_csv(SAMPLE_CSV, file_name="ventes.csv")


async def test_load_csv_summary(loaded):
    assert loaded["file_name"] == "ventes.csv"
    assert loaded["n_rows"] == 6
    assert loaded["n_columns"] == 5
    names = [c["name"] for c in loaded["columns"]]
    assert names == ["region", "produit", "unites", "prix_unitaire", "date"]


async def test_load_csv_rejects_empty():
    with pytest.raises(Exception, match="vide"):
        await load_csv("   ")


async def test_describe_columns(loaded):
    result = await describe_columns()
    assert result["n_rows"] == 6
    by_name = {c["name"]: c for c in result["columns"]}
    assert by_name["unites"]["min"] == 3
    assert by_name["unites"]["max"] == 100
    assert by_name["region"]["most_frequent"][0]["count"] == 2
    assert by_name["region"]["null"] == 0


async def test_preview_rows(loaded):
    result = await preview_rows(limit=2, start=1)
    assert result["returned"] == 2
    assert result["rows"][0]["region"] == "Sud"


async def test_filter_rows_numeric(loaded):
    result = await filter_rows(column="unites", op="gt", value=20)
    assert result["matched_rows"] == 3


async def test_filter_rows_contains_and_null(loaded):
    result = await filter_rows(column="produit", op="contains", value="cRAy")
    assert result["matched_rows"] == 2
    result = await filter_rows(column="prix_unitaire", op="is_null")
    assert result["matched_rows"] == 0


async def test_filter_rows_unknown_column(loaded):
    with pytest.raises(Exception, match="Colonne inconnue"):
        await filter_rows(column="ville", op="eq", value="Paris")


async def test_aggregate_by_group(loaded):
    result = await aggregate_by_group(
        group_by="region",
        metrics=[{"column": "unites", "func": "sum"}, {"column": "produit", "func": "count"}],
    )
    totals = {g["region"]: g["unites_sum"] for g in result["groups"]}
    assert totals == {"Nord": 52, "Sud": 125, "Est": 7, "Ouest": 3}
    assert result["n_groups"] == 4


async def test_aggregate_with_filters_and_sort(loaded):
    result = await aggregate_by_group(
        group_by="produit",
        metrics=[{"column": "unites", "func": "mean"}],
        filters=[{"column": "region", "op": "ne", "value": "Ouest"}],
        sort_by="unites_mean",
    )
    means = {g["produit"]: g["unites_mean"] for g in result["groups"]}
    assert means["Cahier"] == pytest.approx((12 + 7 + 25) / 3)
    assert result["groups"][0]["produit"] == "Crayon"


async def test_aggregate_bad_sort_column(loaded):
    with pytest.raises(Exception, match="Colonne de tri inconnue"):
        await aggregate_by_group(
            group_by="region",
            metrics=[{"column": "unites", "func": "sum"}],
            sort_by="inexistant",
        )


async def test_tools_without_dataset_fail():
    with pytest.raises(Exception, match="Aucun fichier charg"):
        await describe_columns()


def test_json_records_nan_safe():
    from main import json_records
    import pandas as pd

    frame = pd.DataFrame({"a": [1.0, float("nan")]})
    records = json_records(frame)
    assert records[0]["a"] == 1.0
    assert records[1]["a"] is None
    assert json.dumps(records)
