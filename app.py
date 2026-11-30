"""app.py - Global COVID-19 Dashboard (Streamlit).

An interactive, single-page dashboard for comparing countries on confirmed
cases, confirmed deaths, and case fatality rate.

Data source
-----------
The JHU CSSE COVID-19 Data Repository (time-series files for confirmed cases
and deaths), loaded directly from GitHub every time the cache expires.
JHU stopped updating the repository on 2023-03-10, so the data ends on
2023-03-09. If the live download fails, the app falls back to the bundled
global_health_data.csv so the dashboard never shows a blank page. The sidebar
also lets the user pick that CSV on purpose.

Run locally:   streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

# Raw GitHub URLs of the JHU CSSE global time-series files.
JHU_BASE_URL = (
    "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
    "csse_covid_19_data/csse_covid_19_time_series/"
)
CONFIRMED_URL = JHU_BASE_URL + "time_series_covid19_confirmed_global.csv"
DEATHS_URL = JHU_BASE_URL + "time_series_covid19_deaths_global.csv"

# Bundled fallback / alternative dataset (same folder as this script).
SAMPLE_CSV = Path(__file__).parent / "global_health_data.csv"

SOURCE_JHU = "JHU CSSE (live from GitHub)"
SOURCE_CSV = "Sample CSV (global_health_data.csv)"

MAX_COUNTRIES = 5
METRICS = ["Confirmed Cases", "Confirmed Deaths", "Fatality Rate"]
VIEWS = ["Cumulative", "Daily new (7-day average)"]

# Categorical series colors, assigned in this fixed order (one per country
# slot). Two validated sets: one for light and one for dark Streamlit themes.
PALETTE_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
PALETTE_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]


# --------------------------------------------------------------------------
# Data loading and cleaning (cached)
# --------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner="Downloading JHU CSSE data...")
def load_jhu_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download the raw JHU CSSE confirmed-cases and deaths time series.

    Returns:
        A tuple (confirmed, deaths) of wide DataFrames: one row per
        Province/State + Country/Region and one column per date.

    Raises:
        Exception: Any network or parsing error is propagated so the caller
            can fall back to the bundled CSV.
    """
    confirmed = pd.read_csv(CONFIRMED_URL)
    deaths = pd.read_csv(DEATHS_URL)
    return confirmed, deaths


@st.cache_data(show_spinner=False)
def clean_jhu(confirmed: pd.DataFrame, deaths: pd.DataFrame) -> pd.DataFrame:
    """Turn the two wide JHU tables into one tidy country-by-day table.

    Steps: drop location columns, sum provinces into their country, melt the
    date columns into rows, parse the dates, and join cases with deaths.

    Args:
        confirmed: Wide JHU table of cumulative confirmed cases.
        deaths: Wide JHU table of cumulative deaths.

    Returns:
        DataFrame with columns: date, country, confirmed, deaths.
    """

    def to_long(wide: pd.DataFrame, value_name: str) -> pd.DataFrame:
        # Several countries are split into provinces; add them up per country.
        wide = wide.drop(columns=["Province/State", "Lat", "Long"])
        by_country = wide.groupby("Country/Region").sum().copy()  # copy() defragments the wide frame
        long = by_country.reset_index().melt(
            id_vars="Country/Region", var_name="date", value_name=value_name
        )
        long = long.rename(columns={"Country/Region": "country"})
        # JHU column headers look like "1/22/20" (month/day/two-digit year).
        long["date"] = pd.to_datetime(long["date"], format="%m/%d/%y")
        return long

    merged = to_long(confirmed, "confirmed").merge(
        to_long(deaths, "deaths"), on=["country", "date"], how="inner"
    )
    return merged


@st.cache_data(show_spinner=False)
def load_sample_csv() -> pd.DataFrame:
    """Load the bundled global_health_data.csv into the tidy format.

    Returns:
        DataFrame with columns: date, country, confirmed, deaths.

    Raises:
        FileNotFoundError: If the CSV is not next to app.py.
    """
    df = pd.read_csv(SAMPLE_CSV, parse_dates=["Date"])
    df = df.rename(
        columns={
            "Date": "date",
            "Country": "country",
            "Confirmed": "confirmed",
            "Deaths": "deaths",
        }
    )
    return df[["date", "country", "confirmed", "deaths"]]


@st.cache_data(show_spinner=False)
def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived metrics used by the dashboard.

    New columns:
        new_cases / new_deaths: day-over-day change in the cumulative counts.
            Negative values are kept on purpose: they are JHU data corrections,
            and keeping them means the average over any window equals the true
            net change in the cumulative count divided by the window length.
        new_cases_avg7 / new_deaths_avg7: 7-day rolling mean of the above,
            which smooths weekday reporting patterns.
        fatality_rate: deaths / confirmed * 100 (case fatality rate, %).
            Undefined (NaN) while a country has no confirmed cases.

    Args:
        df: Tidy table with date, country, confirmed, deaths.

    Returns:
        A new DataFrame sorted by country and date with the extra columns.
    """
    df = df.sort_values(["country", "date"]).reset_index(drop=True).copy()
    grouped = df.groupby("country")

    for cumulative, new, avg7 in [
        ("confirmed", "new_cases", "new_cases_avg7"),
        ("deaths", "new_deaths", "new_deaths_avg7"),
    ]:
        # First day has no previous value, so use the cumulative count itself.
        daily = grouped[cumulative].diff().fillna(df[cumulative])
        df[new] = daily
        df[avg7] = daily.groupby(df["country"]).transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )

    df["fatality_rate"] = (
        df["deaths"].div(df["confirmed"].where(df["confirmed"] > 0)) * 100
    )
    return df


def get_data(source: str) -> tuple[pd.DataFrame, str]:
    """Load, clean, and enrich the data for the chosen source.

    Tries the live JHU download first when requested; on any failure it warns
    the user and falls back to the bundled CSV.

    Args:
        source: SOURCE_JHU or SOURCE_CSV.

    Returns:
        A tuple (data, label) where label names the data actually in use.
    """
    if source == SOURCE_JHU:
        try:
            confirmed, deaths = load_jhu_raw()
            return add_metrics(clean_jhu(confirmed, deaths)), SOURCE_JHU
        except Exception as err:  # network down, GitHub change, parse error...
            st.warning(
                f"Could not load the live JHU data ({type(err).__name__}). "
                "Showing the bundled sample CSV instead."
            )
    try:
        return add_metrics(load_sample_csv()), SOURCE_CSV
    except FileNotFoundError:
        st.error("No data available: the live download failed and "
                 "global_health_data.csv was not found next to app.py.")
        st.stop()


# --------------------------------------------------------------------------
# Helpers for metrics, colors and tables
# --------------------------------------------------------------------------

def metric_column(metric: str, view: str) -> tuple[str, str]:
    """Map the sidebar choices to a DataFrame column and an axis title.

    Args:
        metric: One of METRICS.
        view: One of VIEWS (ignored for Fatality Rate, which is cumulative).

    Returns:
        A tuple (column_name, axis_title).
    """
    daily = view == VIEWS[1]
    if metric == "Confirmed Cases":
        return (
            ("new_cases_avg7", "New confirmed cases per day (7-day avg)")
            if daily else ("confirmed", "Cumulative confirmed cases")
        )
    if metric == "Confirmed Deaths":
        return (
            ("new_deaths_avg7", "New deaths per day (7-day avg)")
            if daily else ("deaths", "Cumulative confirmed deaths")
        )
    return "fatality_rate", "Case fatality rate (%)"


def is_dark_theme() -> bool:
    """Return True when Streamlit is rendering with a dark theme."""
    try:
        return st.context.theme.type == "dark"
    except Exception:  # older Streamlit versions have no st.context.theme
        return False


def assign_colors(selected: list[str]) -> dict[str, str]:
    """Give each selected country a stable color slot.

    A country keeps its color while it stays selected, so adding or removing
    another country never repaints the remaining lines.

    Args:
        selected: Currently selected country names.

    Returns:
        Mapping of country name to hex color.
    """
    palette = PALETTE_DARK if is_dark_theme() else PALETTE_LIGHT
    slots: dict[str, int] = st.session_state.setdefault("color_slots", {})

    # Free the slots of countries that were deselected.
    for country in [c for c in slots if c not in selected]:
        del slots[country]
    # Give new countries the first free slot.
    for country in selected:
        if country not in slots:
            used = set(slots.values())
            slots[country] = next(i for i in range(MAX_COUNTRIES) if i not in used)
    return {c: palette[slots[c]] for c in selected}


# --------------------------------------------------------------------------
# Dashboard sections
# --------------------------------------------------------------------------

def plot_trends(df: pd.DataFrame, column: str, y_title: str,
                colors: dict[str, str]) -> go.Figure:
    """Build the interactive multi-country line chart.

    Args:
        df: Rows already filtered to the selected countries and date range.
        column: Column to plot on the y-axis.
        y_title: Y-axis title.
        colors: Country-to-color mapping.

    Returns:
        A Plotly figure with one line per country and a shared hover tooltip.
    """
    fig = px.line(
        df, x="date", y=column, color="country",
        color_discrete_map=colors,
        category_orders={"country": list(colors)},
        labels={"date": "Date", column: y_title, "country": "Country"},
    )
    fig.update_traces(line_width=2)
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        margin=dict(l=0, r=0, t=10, b=0),
        height=420,
        xaxis_title=None,
    )
    if column == "fatality_rate":
        fig.update_yaxes(ticksuffix="%")
    return fig


def summary_table(df: pd.DataFrame, column: str, metric: str,
                  selected: list[str]) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Build the cumulative summary table at the latest available date.

    Args:
        df: The full cleaned dataset (not date-filtered).
        column: Cumulative column to report (confirmed, deaths, fatality_rate).
        metric: Display name of the metric, used as the column header.
        selected: Selected country names.

    Returns:
        A tuple (table, latest_date). The table has a Country column and the
        metric column, sorted by the metric in descending order.
    """
    latest = df["date"].max()
    today = df[(df["date"] == latest) & (df["country"].isin(selected))]
    table = (
        today[["country", column]]
        .rename(columns={"country": "Country", column: metric})
        .sort_values(metric, ascending=False)
        .reset_index(drop=True)
    )
    return table, latest


def weekly_average(df: pd.DataFrame, selected: list[str],
                   kind: str) -> pd.DataFrame:
    """Average the new daily cases or deaths over the last 7 days.

    Args:
        df: The full cleaned dataset.
        selected: Selected country names.
        kind: "Cases" or "Deaths".

    Returns:
        DataFrame with columns Country and Average, sorted high to low.
    """
    new_col = "new_cases" if kind == "Cases" else "new_deaths"
    latest = df["date"].max()
    window = df[
        (df["country"].isin(selected))
        & (df["date"] > latest - pd.Timedelta(days=7))
    ]
    avg = window.groupby("country")[new_col].mean().reset_index()
    avg.columns = ["Country", "Average"]
    return avg.sort_values("Average", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Main app
# --------------------------------------------------------------------------

def main() -> None:
    """Lay out the page and wire the widgets to the four dashboard sections."""
    st.set_page_config(page_title="Global COVID-19 Dashboard", layout="wide")
    st.title("Global COVID-19 Dashboard")
    st.caption("Compare up to five countries on confirmed cases, deaths, "
               "and case fatality rate.")

    # ---- Sidebar: data source, country selector, metric selector ----------
    st.sidebar.header("Controls")
    source = st.sidebar.selectbox(
        "Data source", [SOURCE_JHU, SOURCE_CSV],
        help="JHU is downloaded live. The CSV is a small synthetic sample.",
    )
    df, used_source = get_data(source)

    countries = sorted(df["country"].unique())
    preferred = ["US", "United States", "India", "Brazil", "Germany"]
    defaults = [c for c in preferred if c in countries][:3] or countries[:3]
    selected = st.sidebar.multiselect(
        f"Countries (1 to {MAX_COUNTRIES})",
        options=countries,
        default=defaults,
        max_selections=MAX_COUNTRIES,
        key=f"countries_{used_source}",  # reset choices if the source changes
    )
    metric = st.sidebar.radio("Metric", METRICS)
    view = st.sidebar.radio(
        "Trend view", VIEWS,
        disabled=(metric == "Fatality Rate"),
        help="Fatality rate is always shown cumulatively.",
    )

    # ---- Error handling: nothing selected ---------------------------------
    if not selected:
        st.warning("Select at least one country in the sidebar to see data.")
        st.stop()

    colors = assign_colors(selected)
    column, y_title = metric_column(metric, view)
    first_date, last_date = df["date"].min().date(), df["date"].max().date()
    st.caption(f"Data: {used_source}. Available "
               f"{first_date:%b %d, %Y} to {last_date:%b %d, %Y}.")

    # ---- Section 1: trend visualization with date slider ------------------
    st.subheader("Trend")
    date_range = st.slider(
        "Date range", min_value=first_date, max_value=last_date,
        value=(first_date, last_date), format="YYYY-MM-DD",
    )
    # Error handling: the slider should always return (start, end), but guard.
    if len(date_range) != 2 or date_range[0] > date_range[1]:
        st.warning("Invalid date range: the start date must not be after "
                   "the end date.")
        st.stop()
    start, end = map(pd.Timestamp, date_range)

    in_view = df[(df["country"].isin(selected))
                 & (df["date"] >= start) & (df["date"] <= end)]
    if in_view.empty:
        st.warning("No data for the selected countries in this date range.")
        st.stop()
    st.plotly_chart(plot_trends(in_view, column, y_title, colors),
                    width="stretch")

    # ---- Section 2: summary table ------------------------------------------
    st.subheader("Summary table")
    # The table always uses the cumulative column, whatever the trend view.
    cumulative_col = {"Confirmed Cases": "confirmed",
                      "Confirmed Deaths": "deaths",
                      "Fatality Rate": "fatality_rate"}[metric]
    table, latest = summary_table(df, cumulative_col, metric, selected)
    st.caption(f"Cumulative values as of {latest:%b %d, %Y} "
               "(latest available date), sorted high to low.")
    number_format = "%.2f%%" if metric == "Fatality Rate" else "%d"
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={metric: st.column_config.NumberColumn(
            metric, format=number_format)},
    )

    # ---- Section 3: comparative analysis (bar chart) ------------------------
    st.subheader("Comparative analysis")
    kind = st.radio("Compare new daily", ["Cases", "Deaths"], horizontal=True)
    avg = weekly_average(df, selected, kind)
    st.caption(f"Average new daily {kind.lower()} over the 7 days ending "
               f"{latest:%b %d, %Y}.")
    bar = px.bar(
        avg, x="Country", y="Average", color="Country",
        color_discrete_map=colors, text_auto=",.0f",
        labels={"Average": f"Avg new {kind.lower()} per day"},
    )
    bar.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0),
                      height=360, xaxis_title=None)
    st.plotly_chart(bar, width="stretch")


if __name__ == "__main__":
    main()
