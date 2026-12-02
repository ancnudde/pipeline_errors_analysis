#!/usr/bin/env python3
"""
Dashboard d'analyse des rapports d'erreurs du pipeline (errors_reports/*.json).

Lancement :
    streamlit run analysis.py

Ou avec un dossier de rapports personnalise :
    streamlit run analysis.py -- --folder /chemin/vers/errors_reports
Ou avec un fichier all_with_babine personnalise :
    streamlit run analysis.py -- --babine /chemin/vers/all_with_babine.json

Le dashboard agrega les resultats de tous les fichiers JSON du dossier :
  - taux de passage des "checks" (target / study / herb / drug)
  - erreurs par champ herb/drug (initial_value vs value corrigee)
  - repartition des "error_types"
  - comparaison des resumes corriges avec les resumes originaux generes
    (all_with_babine.json, jointure par DOI, score de similarite difflib,
    diff mot a mot surligne + navigation precedent/suivant entre rapports)
  - explorateur detaille par rapport (DOI)
"""

from __future__ import annotations

import difflib
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_FOLDER = Path(__file__).resolve().parent / "errors_reports"
DEFAULT_BABINE_FILE = Path(__file__).resolve().parent / "all_with_babine.json"
CHECK_KEYS = ["target", "study", "herb", "drug"]
BAR_COLOR = "#4C78A8"
ERROR_COLOR = "#E45756"


def get_folder() -> Path:
    """Dossier des rapports : argument --folder, sinon errors_reports/ a cote du script."""
    args = sys.argv[1:]
    if "--folder" in args:
        idx = args.index("--folder")
        if idx + 1 < len(args):
            return Path(args[idx + 1])
    return DEFAULT_FOLDER


def get_babine_file() -> Path:
    """Fichier all_with_babine.json : argument --babine, sinon a cote du script."""
    args = sys.argv[1:]
    if "--babine" in args:
        idx = args.index("--babine")
        if idx + 1 < len(args):
            return Path(args[idx + 1])
    return DEFAULT_BABINE_FILE


def short(text: str, n: int = 70) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


# --------------------------------------------------------------------------- #
# Chargement et aplatissement des donnees
# --------------------------------------------------------------------------- #


@st.cache_data(show_spinner=False)
def load_reports(folder: str) -> list[dict]:
    reports: list[dict] = []
    for path in sorted(Path(folder).glob("*.json")):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        data["_file"] = path.name
        reports.append(data)
    return reports


@st.cache_data(show_spinner=False)
def load_babine_index(path: str) -> dict:
    """Indexe all_with_babine.json par DOI : {doi: [entries...]} (plusieurs entrees possibles par DOI)."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    index: dict[str, list[dict]] = {}
    for _pdf, entries in data.items():
        for entry in entries:
            doi = str((entry.get("metadata") or {}).get("doi") or "").strip()
            if doi:
                index.setdefault(doi, []).append(entry)
    return index


def entry_en_text(entry: dict) -> str:
    return str((entry.get("translations") or {}).get("english_text") or entry.get("EN") or "")


def entry_fr_text(entry: dict) -> str:
    return str((entry.get("translations") or {}).get("french_text") or "")


def _similarity(a: str, b: str) -> float | None:
    if not a or not b:
        return None
    return difflib.SequenceMatcher(None, a, b).ratio()


def _diff_tokens(original: str, corrected: str):
    """Decoupe en tokens (mots + espaces) et renvoie (opcodes, tokens_orig, tokens_corr)."""
    orig = re.split(r"(\s+)", original)
    corr = re.split(r"(\s+)", corrected)
    sm = difflib.SequenceMatcher(None, orig, corr, autojunk=False)
    return sm.get_opcodes(), orig, corr


def diff_counts(original: str, corrected: str) -> tuple[int, int]:
    """Nombre de mots ajoutes / supprimes entre l'original et la version corrigee."""
    opcodes, orig, corr = _diff_tokens(original, corrected)
    added = sum(sum(1 for t in corr[j1:j2] if t.strip()) for tag, _, _, j1, j2 in opcodes if tag in ("insert", "replace"))
    removed = sum(sum(1 for t in orig[i1:i2] if t.strip()) for tag, i1, i2, _, _ in opcodes if tag in ("delete", "replace"))
    return added, removed


def diff_html(original: str, corrected: str) -> str:
    """Diff mot a mot en HTML : vert = ajoute dans la version corrigee, rouge barre = retire de l'original."""
    opcodes, orig, corr = _diff_tokens(original, corrected)
    parts = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            parts.append(html.escape("".join(orig[i1:i2])))
        else:
            if tag in ("delete", "replace"):
                parts.append('<span class="diff-del">' + html.escape("".join(orig[i1:i2])) + "</span>")
            if tag in ("insert", "replace"):
                parts.append('<span class="diff-add">' + html.escape("".join(corr[j1:j2])) + "</span>")
    css = (
        "<style>"
        ".diff-del{background:#f8d7da;text-decoration:line-through;}"
        ".diff-add{background:#d4edda;}"
        ".diff-box{white-space:pre-wrap;font-size:0.9rem;line-height:1.55;}"
        "</style>"
    )
    return css + '<div class="diff-box">' + "".join(parts) + "</div>"


def compare_summaries(reports: list[dict], babine_index: dict) -> pd.DataFrame:
    """Compare les resumes corriges de chaque rapport avec les resumes originaux generes.

    Jointure par DOI ; si plusieurs entrees partagent le DOI, on retient celle dont le
    resume anglais est le plus proche du english_summary du rapport.
    Retourne une ligne par rapport : matched, sim_en, sim_fr, orig_en, orig_fr.
    """
    rows = []
    for i, r in enumerate(reports):
        doi = str(r.get("doi", ""))
        rep_en = str(r.get("english_summary", ""))
        rep_fr = str(r.get("french_summary", ""))
        candidates = babine_index.get(doi, [])
        if not candidates:
            rows.append({"report": i, "doi": doi, "matched": False, "sim_en": None, "sim_fr": None, "orig_en": "", "orig_fr": ""})
            continue
        best, best_score = candidates[0], -1.0
        for entry in candidates:
            score = _similarity(rep_en, entry_en_text(entry)) or 0.0
            if score > best_score:
                best, best_score = entry, score
        rows.append(
            {
                "report": i,
                "doi": doi,
                "matched": True,
                "sim_en": _similarity(rep_en, entry_en_text(best)),
                "sim_fr": _similarity(rep_fr, entry_fr_text(best)),
                "orig_en": entry_en_text(best),
                "orig_fr": entry_fr_text(best),
            }
        )
    return pd.DataFrame(rows)


def get_field_names(reports: list[dict]) -> list[str]:
    """Liste ordonnee des champs herb/drug presents dans les rapports."""
    names: list[str] = []
    for r in reports:
        for key in r.get("herb_drug_fields", {}):
            if key not in names:
                names.append(key)
    return names


def flatten_fields(reports: list[dict]) -> pd.DataFrame:
    """Une ligne par (rapport, champ) avec initial_value, value corrigee, indicateur d'erreur."""
    rows = []
    for i, r in enumerate(reports):
        for field, val in r.get("herb_drug_fields", {}).items():
            if isinstance(val, dict):
                initial = val.get("initial_value", "")
                value = val.get("value", "")
                rows.append(
                    {
                        "report": i,
                        "doi": r.get("doi", ""),
                        "file": r.get("_file", ""),
                        "field": field,
                        "initial_value": initial,
                        "value": value,
                        "error": bool(val.get("error", False)),
                        "corrected": initial != value,
                    }
                )
            else:  # securite si un champ est une valeur simple
                rows.append(
                    {
                        "report": i,
                        "doi": r.get("doi", ""),
                        "file": r.get("_file", ""),
                        "field": field,
                        "initial_value": val,
                        "value": val,
                        "error": False,
                        "corrected": False,
                    }
                )
    return pd.DataFrame(rows)


def summarize_reports(reports: list[dict]) -> pd.DataFrame:
    """Une ligne par rapport : checks, compteurs d'erreurs, error_types."""
    rows = []
    for i, r in enumerate(reports):
        checks = r.get("checks", {})
        fields = r.get("herb_drug_fields", {})
        n_err = sum(1 for v in fields.values() if isinstance(v, dict) and v.get("error"))
        n_corr = sum(
            1 for v in fields.values() if isinstance(v, dict) and v.get("initial_value") != v.get("value")
        )
        error_types = [e for e in (r.get("error_types") or []) if e]
        row = {
            "report": i,
            "doi": r.get("doi", ""),
            "file": r.get("_file", ""),
            "n_field_errors": n_err,
            "n_corrected": n_corr,
            "n_fields": len(fields),
            "error_types_list": error_types,
            "error_types": ", ".join(error_types),
            "babine_score": r.get("manual_babine_score", ""),
            **{f"check_{k}": bool(checks.get(k, False)) for k in CHECK_KEYS},
        }
        rows.append(row)
    return pd.DataFrame(rows)


def field_statistics(fields_df: pd.DataFrame) -> pd.DataFrame:
    """Agregats par champ : erreurs, taux d'erreur, corrections, valeurs distinctes, valeur la plus frequ ente."""
    if fields_df.empty:
        return pd.DataFrame()
    stats = (
        fields_df.groupby("field")
        .agg(
            total=("error", "size"),
            errors=("error", "sum"),
            corrected=("corrected", "sum"),
            distinct_values=("value", "nunique"),
        )
        .reset_index()
    )
    stats["error_rate"] = stats["errors"] / stats["total"]
    top_values = (
        fields_df.groupby("field")["value"].agg(lambda s: s.value_counts().index[0] if len(s) else "").rename("top_value")
    )
    return stats.merge(top_values, on="field").sort_values("errors", ascending=False)


# --------------------------------------------------------------------------- #
# Graphiques
# --------------------------------------------------------------------------- #


def fig_checks(rep_df: pd.DataFrame):
    rows = []
    for k in CHECK_KEYS:
        passed = int(rep_df[f"check_{k}"].sum())
        rows.append({"check": k, "status": "passed", "count": passed})
        rows.append({"check": k, "status": "failed", "count": len(rep_df) - passed})
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="check",
        y="count",
        color="status",
        barmode="stack",
        text="count",
        color_discrete_map={"passed": "#54A24B", "failed": ERROR_COLOR},
        title="Checks de validation par rapport (passed / failed)",
    )
    fig.update_traces(textposition="inside", insidetextanchor="middle")
    fig.update_layout(yaxis_title="Nombre de rapports", legend_title="", height=380)
    return fig


def fig_field_errors(field_stats: pd.DataFrame):
    df = field_stats.sort_values("errors", ascending=True)
    labels = [f"{int(e)}/{int(t)} ({r:.0%})" for e, t, r in zip(df["errors"], df["total"], df["error_rate"])]
    fig = px.bar(
        df,
        x="errors",
        y="field",
        orientation="h",
        text=labels,
        color="error_rate",
        color_continuous_scale="Reds",
        range_color=[0, max(df["error_rate"].max(), 0.05)],
        title="Erreurs par champ herb/drug (nb erreurs / nb rapports, taux)",
        hover_data={"corrected": True, "distinct_values": True, "top_value": True},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Nombre de rapports avec erreur sur ce champ", coloraxis_showscale=False, height=420)
    return fig


def fig_error_types(reports: list[dict]):
    counter = Counter(e for r in reports for e in (r.get("error_types") or []) if e)
    if not counter:
        return None
    df = pd.DataFrame(counter.most_common(), columns=["error_type", "reports"])
    fig = px.pie(
        df,
        names="error_type",
        values="reports",
        hole=0.45,
        title="Repartition des error_types (nb de rapports concernes)",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=420)
    return fig


def fig_value_distribution(fields_df: pd.DataFrame, field: str, top_n: int = 15):
    sub = fields_df[fields_df["field"] == field]
    counts = sub["value"].value_counts().head(top_n)
    df = pd.DataFrame({"value": [short(v) for v in counts.index], "count": counts.values})
    fig = px.bar(
        df,
        x="count",
        y="value",
        orientation="h",
        text="count",
        title=f"Distribution des valeurs corrigees pour le champ « {field} » (top {top_n})",
        color_discrete_sequence=[BAR_COLOR],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis=dict(autorange="reversed"), height=max(300, 28 * len(df) + 120), xaxis_title="Nb rapports")
    return fig


# --------------------------------------------------------------------------- #
# Application Streamlit
# --------------------------------------------------------------------------- #


def main() -> None:
    st.set_page_config(page_title="Pipeline Errors Analysis", page_icon="📊", layout="wide")

    folder = get_folder()
    st.title("📊 Analyse des rapports d'erreurs du pipeline")
    st.caption(f"Dossier analysé : `{folder}` — {len(list(folder.glob('*.json')))} fichiers JSON")

    reports = load_reports(str(folder))
    if not reports:
        st.error(f"Aucun fichier JSON trouvé dans {folder}")
        return

    fields_df = flatten_fields(reports)
    rep_df = summarize_reports(reports)
    fstats = field_statistics(fields_df)

    # Comparaison des resumes corriges avec les resumes originaux (all_with_babine.json)
    babine_file = get_babine_file()
    if babine_file.exists():
        sim_df = compare_summaries(reports, load_babine_index(str(babine_file)))
        rep_df = rep_df.merge(sim_df, on=["report", "doi"], how="left")
        n_matched = int(rep_df["matched"].sum())
    else:
        rep_df["matched"] = False
        rep_df["sim_en"] = None
        rep_df["sim_fr"] = None
        rep_df["orig_en"] = ""
        rep_df["orig_fr"] = ""
        n_matched = 0
        st.warning(f"Fichier `{babine_file}` introuvable : comparaison avec les resumes originaux desactivee.")

    # ------------------------------------------------------------------ #
    # Filtres (sidebar)
    # ------------------------------------------------------------------ #
    st.sidebar.header("🔎 Filtres (vues par rapport)")
    check_filter = st.sidebar.multiselect("Checks passes obligatoires", CHECK_KEYS)
    all_ets = sorted({e for r in reports for e in (r.get("error_types") or []) if e})
    et_filter = st.sidebar.multiselect("Contient un error_type", all_ets)
    only_errors = st.sidebar.checkbox("Uniquement les rapports avec ≥ 1 champ en erreur")
    search = st.sidebar.text_input("Recherche DOI / nom de fichier")

    mask = pd.Series(True, index=rep_df.index)
    for k in check_filter:
        mask &= rep_df[f"check_{k}"]
    if et_filter:
        mask &= rep_df["error_types_list"].apply(lambda lst: any(e in lst for e in et_filter))
    if only_errors:
        mask &= rep_df["n_field_errors"] > 0
    if search:
        s = search.lower()
        mask &= rep_df["doi"].str.lower().str.contains(s) | rep_df["file"].str.lower().str.contains(s)
    rep_filtered = rep_df[mask].copy()

    # ------------------------------------------------------------------ #
    # KPI
    # ------------------------------------------------------------------ #
    total_reports = len(rep_df)
    total_errors = int(rep_df["n_field_errors"].sum())
    total_fields = int(fields_df.shape[0]) if not fields_df.empty else 0
    error_rate = total_errors / total_fields if total_fields else 0.0
    n_with_errors = int((rep_df["n_field_errors"] > 0).sum())
    n_with_ets = int((rep_df["n_error_types"] > 0).sum()) if "n_error_types" in rep_df else int((rep_df["error_types"] != "").sum())
    target_fails = int((~rep_df["check_target"]).sum())
    n_babine = int((rep_df["babine_score"].astype(str).str.strip() != "").sum())

    st.header("Indicateurs globaux")
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("Rapports analysés", total_reports)
    c2.metric("Champs en erreur", total_errors, f"{error_rate:.1%} des {total_fields} champs")
    c3.metric("Rapports avec ≥ 1 erreur", f"{n_with_errors}/{total_reports}", f"{n_with_errors / total_reports:.0%}")
    c4.metric("Erreurs / rapport (moyenne)", f"{rep_df['n_field_errors'].mean():.2f}", f"écart-type {rep_df['n_field_errors'].std():.2f}")
    c5.metric("Rapports avec error_types", f"{n_with_ets}/{total_reports}")
    c6.metric("Check 'target' en échec", target_fails, f"Babine renseigné : {n_babine}")
    mean_sim = rep_df["sim_en"].mean()
    c7.metric("Similarité moy. résumé EN vs original", f"{mean_sim:.0%}" if pd.notna(mean_sim) else "—", f"{n_matched}/{total_reports} matchés par DOI")

    st.divider()

    # ------------------------------------------------------------------ #
    # Ligne 1 : checks + error_types
    # ------------------------------------------------------------------ #
    st.header("1. Checks de validation et types d'erreur")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.plotly_chart(fig_checks(rep_df), width="stretch")
        failed = rep_df[~rep_df["check_target"]]
        if not failed.empty:
            st.caption("Rapports avec check `target` = false :")
            for _, row in failed.iterrows():
                st.caption(f"- `{row['doi']}` — {short(row['file'], 90)}")
    with col_b:
        fig_et = fig_error_types(reports)
        if fig_et is not None:
            st.plotly_chart(fig_et, width="stretch")
        else:
            st.info("Aucun error_type renseigné dans les rapports.")

    # ------------------------------------------------------------------ #
    # Ligne 2 : erreurs par champ
    # ------------------------------------------------------------------ #
    st.header("2. Erreurs par champ herb/drug")
    st.plotly_chart(fig_field_errors(fstats), width="stretch")
    with st.expander("📋 Tableau détaillé des statistiques par champ"):
        show = fstats.copy()
        show["error_rate"] = show["error_rate"].map("{:.1%}".format)
        show["top_value"] = show["top_value"].map(lambda v: short(v, 60))
        st.dataframe(
            show.rename(
                columns={
                    "field": "Champ",
                    "total": "Nb rapports",
                    "errors": "Erreurs",
                    "error_rate": "Taux d'erreur",
                    "corrected": "Valeurs corrigées",
                    "distinct_values": "Valeurs distinctes",
                    "top_value": "Valeur la plus fréquente",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------ #
    # Ligne 3 : distribution des valeurs d'un champ
    # ------------------------------------------------------------------ #
    st.header("3. Distribution des valeurs d'un champ")
    field_names = get_field_names(reports)
    sel_field = st.selectbox("Champ à inspecter", field_names, index=field_names.index("Target") if "Target" in field_names else 0)
    st.plotly_chart(fig_value_distribution(fields_df, sel_field), width="stretch")

    # ------------------------------------------------------------------ #
    # Ligne 4 : par rapport (filtrable)
    # ------------------------------------------------------------------ #
    st.header("4. Vue par rapport (soumise aux filtres)")
    st.caption(f"{len(rep_filtered)} rapport(s) après filtres")

    table_cols = [
        "doi", "file", "check_target", "check_study", "check_herb", "check_drug",
        "n_field_errors", "n_corrected", "error_types", "babine_score", "sim_en", "sim_fr",
    ]
    table = rep_filtered[table_cols].rename(
        columns={
            "doi": "DOI", "file": "Fichier",
            "check_target": "target", "check_study": "study", "check_herb": "herb", "check_drug": "drug",
            "n_field_errors": "Nb erreurs", "n_corrected": "Nb corrigés",
            "error_types": "Error types", "babine_score": "Babine",
            "sim_en": "Sim. EN vs original", "sim_fr": "Sim. FR vs original",
        }
    )
    for col in ["Sim. EN vs original", "Sim. FR vs original"]:
        table[col] = table[col].map(lambda v: f"{v:.0%}" if pd.notna(v) else "—")
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption("Similarité = ratio difflib.SequenceMatcher entre le résumé corrigé du rapport et le résumé original généré (all_with_babine.json) ; 100% = identiques, « — » = DOI non trouvé.")

    # ------------------------------------------------------------------ #
    # Ligne 5 : comparaison des resumes, navigation precedent / suivant
    # ------------------------------------------------------------------ #
    st.header("5. Comparaison des résumés (navigation ◀ ▶)")
    matched_positions = [int(i) for i in rep_df.index[rep_df["matched"]]]
    if not matched_positions:
        st.info("Aucune correspondance DOI trouvée avec all_with_babine.json : navigation indisponible.")
    else:
        if "cmp_pos" not in st.session_state:
            st.session_state.cmp_pos = 0
        st.session_state.cmp_pos = max(0, min(int(st.session_state.cmp_pos), len(matched_positions) - 1))

        def _cmp_prev() -> None:
            st.session_state.cmp_pos = max(0, int(st.session_state.cmp_pos) - 1)

        def _cmp_next() -> None:
            st.session_state.cmp_pos = min(len(matched_positions) - 1, int(st.session_state.cmp_pos) + 1)

        nav_prev, nav_mid, nav_next = st.columns([1, 6, 1])
        with nav_prev:
            st.button("◀ Précédent", key="cmp_prev", on_click=_cmp_prev, disabled=st.session_state.cmp_pos == 0)
        with nav_next:
            st.button("Suivant ▶", key="cmp_next", on_click=_cmp_next, disabled=st.session_state.cmp_pos == len(matched_positions) - 1)

        pos = int(st.session_state.cmp_pos)
        idx = matched_positions[pos]
        r = reports[idx]
        sim_en = rep_df.loc[idx, "sim_en"]
        sim_fr = rep_df.loc[idx, "sim_fr"]
        with nav_mid:
            st.markdown(f"**Rapport {pos + 1} / {len(matched_positions)}** — `{r.get('doi', '')}`  \n{short(r.get('_file', ''), 90)}")

        add_en, del_en = diff_counts(rep_df.loc[idx, "orig_en"], r.get("english_summary") or "")
        add_fr, del_fr = diff_counts(rep_df.loc[idx, "orig_fr"], r.get("french_summary") or "")
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Sim. résumé EN vs original", f"{sim_en:.0%}" if pd.notna(sim_en) else "—")
        n2.metric("Sim. résumé FR vs original", f"{sim_fr:.0%}" if pd.notna(sim_fr) else "—")
        n3.metric("Diff EN (ajoutés / supprimés)", f"{add_en} / {del_en}")
        n4.metric("Diff FR (ajoutés / supprimés)", f"{add_fr} / {del_fr}")

        st.caption("Vert = ajouté dans la version corrigée · Rouge barré = présent dans l'original mais supprimé ou modifié")
        tab_en, tab_fr = st.tabs(["English", "Français"])
        with tab_en:
            st.markdown(diff_html(rep_df.loc[idx, "orig_en"], r.get("english_summary") or ""), unsafe_allow_html=True)
            ce, co = st.columns(2)
            ce.markdown("**Résumé corrigé (rapport d'erreur)**")
            ce.write(r.get("english_summary") or "(vide)")
            co.markdown("**Résumé original généré**")
            co.write(rep_df.loc[idx, "orig_en"] or "(absent)")
        with tab_fr:
            st.markdown(diff_html(rep_df.loc[idx, "orig_fr"], r.get("french_summary") or ""), unsafe_allow_html=True)
            cf, cg = st.columns(2)
            cf.markdown("**Résumé corrigé (rapport d'erreur)**")
            cf.write(r.get("french_summary") or "(vide)")
            cg.markdown("**Résumé original généré**")
            cg.write(rep_df.loc[idx, "orig_fr"] or "(absent)")

    # ------------------------------------------------------------------ #
    # Explorateur détaillé d'un rapport
    # ------------------------------------------------------------------ #
    st.header("6. Explorateur détaillé d'un rapport")
    options = {f"{r['doi']}  —  {short(r['file'], 70)}": i for i, r in rep_df.iterrows()}
    label = st.selectbox("Rapport", list(options.keys()))
    idx = options[label]
    r = reports[idx]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Champs en erreur", int(rep_df.loc[idx, "n_field_errors"]))
    m2.metric("Valeurs corrigées", int(rep_df.loc[idx, "n_corrected"]))
    m3.metric("Error types", len(r.get("error_types") or []))
    m4.metric("Babine score", repr(r.get("manual_babine_score", "")))
    sim_en = rep_df.loc[idx, "sim_en"]
    sim_fr = rep_df.loc[idx, "sim_fr"]
    m5.metric("Sim. résumé EN vs original", f"{sim_en:.0%}" if pd.notna(sim_en) else "—")
    m6.metric("Sim. résumé FR vs original", f"{sim_fr:.0%}" if pd.notna(sim_fr) else "—")

    sub = fields_df[fields_df["report"] == idx][["field", "initial_value", "value", "error", "corrected"]].rename(
        columns={"field": "Champ", "initial_value": "Valeur initiale", "value": "Valeur corrigée", "error": "Erreur", "corrected": "Corrigé"}
    )

    def highlight(row):
        if row["Erreur"]:
            return ["background-color: #f8d7da"] * len(row)
        if row["Corrigé"]:
            return ["background-color: #fff3cd"] * len(row)
        return [""] * len(row)

    try:
        st.dataframe(sub.style.apply(highlight, axis=1), width="stretch", hide_index=True)
    except AttributeError:  # jinja2 absent : affichage simple avec colonne statut
        sub["statut"] = sub.apply(
            lambda row: "ERREUR" if row["Erreur"] else ("corrigé" if row["Corrigé"] else ""), axis=1
        )
        st.dataframe(sub, width="stretch", hide_index=True)
    st.caption("Rouge = erreur signalée · Jaune = valeur corrigée par rapport à la valeur initiale")

    if r.get("error_types"):
        st.write("**Error types :**", " · ".join(f"`{e}`" for e in r["error_types"]))
    if r.get("other_errors"):
        st.write("**Other errors :**")
        st.info(str(r["other_errors"]))
    with st.expander("Textes du rapport (hedrine / summaries)"):
        st.markdown("**initial_hedrine_text**")
        st.write(r.get("initial_hedrine_text") or "(vide)")
        st.markdown("**english_summary**")
        st.write(r.get("english_summary") or "(vide)")
        st.markdown("**french_summary**")
        st.write(r.get("french_summary") or "(vide)")

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #
    st.header("7. Export des données agrégées")
    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "⬇️ Télécharger les stats par champ (CSV)",
            fstats.to_csv(index=False).encode("utf-8"),
            file_name="field_statistics.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            "⬇️ Télécharger le détail rapport × champ (CSV)",
            fields_df.to_csv(index=False).encode("utf-8"),
            file_name="report_field_details.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
