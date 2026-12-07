"""Agent analyste de données conversationnel.

L'utilisateur colle un lien vers un fichier CSV de son Google Drive, puis pose
ses questions en langage naturel. Le fichier est récupéré via la connexion
Google Drive de l'utilisateur (connector `google_drive_mcp`), puis analysé avec
des outils fixes : aucun shell, aucun système de fichiers, aucun sous-agent
(`NoSandbox` par défaut, skills/sous-agents/processus désactivés).
"""

from __future__ import annotations

import contextlib
import io
import json
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from mistralai import agents

AGENT_NAME = "drive-analyst"
MODEL = "mistral-large-4"

FilterOp = Literal[
    "eq",
    "ne",
    "gt",
    "ge",
    "lt",
    "le",
    "contains",
    "starts_with",
    "ends_with",
    "is_null",
    "not_null",
]
AggFunc = Literal["count", "sum", "mean", "min", "max", "median", "nunique"]


class Dataset:
    def __init__(self, name: str, frame: pd.DataFrame) -> None:
        self.name = name
        self.frame = frame


_SESSION_DATASETS: dict[str, Dataset] = {}


def _dataset(ctx: agents.ToolCallbackContext) -> Dataset:
    dataset = _SESSION_DATASETS.get(ctx.session.id)
    if dataset is None:
        raise agents.ToolError(
            "Aucun fichier chargé pour cette session. Demandez à l'utilisateur son lien Google "
            "Drive, récupérez le contenu avec les outils Drive, puis appelez load_csv."
        )
    return dataset


def _require_column(frame: pd.DataFrame, column: str) -> None:
    if column not in frame.columns:
        raise agents.ToolError(
            f"Colonne inconnue: {column!r}. Colonnes disponibles: {list(frame.columns)}"
        )


def _coerce_value(series: pd.Series, value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if pd.api.types.is_numeric_dtype(series):
        if isinstance(value, str):
            with contextlib.suppress(ValueError, TypeError):
                return float(value)
        return value
    if pd.api.types.is_datetime64_any_dtype(series):
        with contextlib.suppress(ValueError, TypeError):
            return pd.to_datetime(value)
    return value


def _apply_filters(frame: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    for item in filters:
        _require_column(frame, item.column)
        series = frame[item.column]
        value = _coerce_value(series, item.value)
        match item.op:
            case "eq":
                mask &= series == value
            case "ne":
                mask &= series != value
            case "gt":
                mask &= series > value
            case "ge":
                mask &= series >= value
            case "lt":
                mask &= series < value
            case "le":
                mask &= series <= value
            case "contains":
                mask &= series.astype("string").str.contains(str(value), case=False, na=False)
            case "starts_with":
                mask &= series.astype("string").str.startswith(str(value), na=False)
            case "ends_with":
                mask &= series.astype("string").str.endswith(str(value), na=False)
            case "is_null":
                mask &= series.isna()
            case "not_null":
                mask &= series.notna()
    return frame[mask]


def json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


class Filter(BaseModel):
    column: str = Field(description="Nom exact de la colonne à filtrer.")
    op: FilterOp = Field(description="Opérateur de comparaison.")
    value: float | str | None = Field(
        default=None,
        description="Valeur de comparaison. Ignorée pour is_null et not_null.",
    )


class Metric(BaseModel):
    column: str = Field(description="Colonne à agréger. Pour count, n'importe quelle colonne.")
    func: AggFunc = Field(description="Fonction d'agrégation.")


@agents.tool(model_access="direct")
async def load_csv(
    ctx: agents.ToolCallbackContext,
    /,
    csv_text: Annotated[str, Field(description="Contenu CSV complet, tel que renvoyé par l'outil Drive.")],
    file_name: Annotated[str, Field(description="Nom du fichier, pour référence.")] = "data.csv",
) -> dict[str, Any]:
    """Charge un CSV en mémoire de session et renvoie un résumé de ses colonnes.

    À appeler juste après avoir récupéré le contenu du fichier avec les outils
    Google Drive. Le jeu de données reste chargé pour toute la session : les
    autres outils l'utilisent sans rechargement.
    """
    if not csv_text.strip():
        raise agents.ToolError("Le contenu CSV reçu est vide.")
    try:
        frame = pd.read_csv(io.StringIO(csv_text))
    except Exception as error:
        raise agents.ToolError(f"Contenu illisible comme CSV: {error}") from error
    if frame.empty:
        raise agents.ToolError("Le CSV ne contient aucune ligne de données.")
    _SESSION_DATASETS[ctx.session.id] = Dataset(file_name, frame)
    columns = [
        {"name": name, "dtype": str(dtype), "non_null": int(frame[name].notna().sum())}
        for name, dtype in frame.dtypes.items()
    ]
    return {
        "file_name": file_name,
        "n_rows": int(len(frame)),
        "n_columns": int(len(frame.columns)),
        "columns": columns,
    }


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
async def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict[str, Any]:
    """Décrit chaque colonne du fichier chargé : type, valeurs manquantes, statistiques.

    Utilisez-le pour découvrir la structure des données ou choisir des colonnes
    pour filter_rows et aggregate_by_group.
    """
    dataset = _dataset(ctx)
    frame = dataset.frame
    columns: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        entry: dict[str, Any] = {
            "name": name,
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "null": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            entry.update(
                {
                    "min": series.min(),
                    "max": series.max(),
                    "mean": round(float(series.mean()), 6),
                    "std": round(float(series.std()), 6),
                }
            )
        else:
            entry["most_frequent"] = [
                {"value": value, "count": int(count)}
                for value, count in series.value_counts(dropna=True).head(5).items()
            ]
        columns.append(entry)
    return {"file_name": dataset.name, "n_rows": int(len(frame)), "columns": columns}


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
async def preview_rows(
    ctx: agents.ToolCallbackContext,
    /,
    limit: Annotated[int, Field(description="Nombre de lignes à renvoyer (max 50).")] = 10,
    start: Annotated[int, Field(description="Index de la première ligne (0 = début).")] = 0,
) -> dict[str, Any]:
    """Renvoie des lignes brutes du fichier chargé, à partir de `start`."""
    dataset = _dataset(ctx)
    limit = max(1, min(limit, 50))
    window = dataset.frame.iloc[start : start + limit]
    return {
        "file_name": dataset.name,
        "n_rows": int(len(dataset.frame)),
        "returned": int(len(window)),
        "start": int(start),
        "rows": json_records(window),
    }


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
async def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    column: Annotated[str, Field(description="Colonne à filtrer.")],
    op: Annotated[FilterOp, Field(description="Opérateur de comparaison.")],
    value: Annotated[float | str | None, Field(description="Valeur de comparaison.")] = None,
    limit: Annotated[int, Field(description="Nombre maximum de lignes renvoyées (max 50).")] = 20,
) -> dict[str, Any]:
    """Filtre les lignes du fichier chargé selon une condition et renvoie un échantillon.

    Renvoie le nombre total de lignes correspondantes et jusqu'à `limit` lignes
    d'exemple.
    """
    dataset = _dataset(ctx)
    _require_column(dataset.frame, column)
    item = Filter(column=column, op=op, value=None if op in ("is_null", "not_null") else value)
    frame = _apply_filters(dataset.frame, [item])
    limit = max(1, min(limit, 50))
    return {
        "file_name": dataset.name,
        "matched_rows": int(len(frame)),
        "returned": min(limit, int(len(frame))),
        "rows": json_records(frame.head(limit)),
    }


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
async def aggregate_by_group(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[str, Field(description="Colonne de regroupement.")],
    metrics: Annotated[
        list[Metric],
        Field(description="Agrégats à calculer, ex. [{column: revenue, func: sum}, {column: id, func: count}]."),
    ],
    filters: Annotated[
        list[Filter] | None,
        Field(description="Filtres appliqués avant le regroupement."),
    ] = None,
    sort_by: Annotated[str | None, Field(description="Colonne de résultat pour trier.")] = None,
    descending: Annotated[bool, Field(description="Tri descendant si vrai.")] = True,
    limit: Annotated[int, Field(description="Nombre maximum de groupes renvoyés (max 100).")] = 50,
) -> dict[str, Any]:
    """Calcule des agrégats par groupe, avec filtres optionnels préalables.

    Renvoie une ligne par groupe avec la valeur de chaque metric. count compte
    les lignes du groupe.
    """
    dataset = _dataset(ctx)
    _require_column(dataset.frame, group_by)
    metrics = [Metric(**m) if isinstance(m, dict) else m for m in metrics]
    filters = [Filter(**f) if isinstance(f, dict) else f for f in filters] if filters else None
    frame = dataset.frame
    if filters:
        frame = _apply_filters(frame, filters)
        if frame.empty:
            return {"file_name": dataset.name, "filtered_rows": 0, "n_groups": 0, "groups": []}
    aggregated = frame.groupby(group_by, dropna=False, observed=True).agg(
        **{f"{metric.column}_{metric.func}": (metric.column, metric.func) for metric in metrics}
    )
    aggregated = aggregated.reset_index()
    if sort_by:
        if sort_by not in aggregated.columns:
            raise agents.ToolError(
                f"Colonne de tri inconnue: {sort_by!r}. Colonnes de résultat: {list(aggregated.columns)}"
            )
        aggregated = aggregated.sort_values(sort_by, ascending=not descending)
    limit = max(1, min(limit, 100))
    return {
        "file_name": dataset.name,
        "filtered_rows": int(len(frame)),
        "n_groups": int(len(aggregated)),
        "returned": min(limit, int(len(aggregated))),
        "groups": json_records(aggregated.head(limit)),
    }


agent = agents.Agent(
    model=MODEL,
    name=AGENT_NAME,
    instructions=(
        "Tu es « Analyste de Données ». L'utilisateur te donne un lien vers un fichier CSV de son "
        "Google Drive, puis te pose des questions en langage naturel. Tu réponds uniquement avec des "
        "chiffres réels issus de ses données.\n\n"
        "## Récupérer le fichier\n"
        "Quand l'utilisateur donne un lien Google Drive :\n"
        "1. Extrais l'identifiant du fichier du lien (formes .../d/<ID>/... ou ...?id=<ID>).\n"
        "2. Vérifie l'accès avec l'outil Drive get_file_metadata (file_id). Si le lien n'est pas une "
        "URL directe ou échoue, cherche le fichier avec search_files et demande confirmation.\n"
        "3. Récupère le contenu avec l'outil Drive download_file_content (file_id).\n"
        "4. Appelle immédiatement load_csv avec le texte CSV complet, sans le résumer, le tronquer "
        "ni le modifier.\n"
        "5. Le fichier reste chargé en mémoire pour toute la session : ne le recharge pas pour les "
        "questions suivantes. Si un outil répond qu'aucun fichier n'est chargé, refais le parcours "
        "de récupération.\n\n"
        "## Analyser et répondre\n"
        "- Découvre la structure avec describe_columns avant la première question d'analyse.\n"
        "- Utilise preview_rows, filter_rows et aggregate_by_group pour répondre. Pour « combien de "
        "X par Y », « moyenne de X pour Y », « top N », utilise aggregate_by_group.\n"
        "- Chaque chiffre de tes réponses doit provenir du résultat d'un outil. N'invente jamais une "
        "valeur, n'extrapole pas. Cite les valeurs exactes renvoyées par les outils.\n"
        "- Si une question dépasse tes outils (jointure entre fichiers, corrélations, graphiques), "
        "dis-le simplement au lieu d'improviser.\n"
        "- Réponds dans la langue de l'utilisateur, de façon concise, avec les chiffres clés et la "
        "méthode utilisée (filtres et agrégats appliqués)."
    ),
    connectors=[agents.connector("google_drive_mcp")],
    tools=[load_csv, describe_columns, preview_rows, filter_rows, aggregate_by_group],
    builtins=agents.Builtins(skills=False, subagents=False, background_processes=False),
)
