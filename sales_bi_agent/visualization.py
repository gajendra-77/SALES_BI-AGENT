import pandas as pd
import plotly.express as px


def generate_charts(df):

    charts = []

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numerical column distribution
    for col in numeric_columns[:3]:

        fig = px.histogram(
            df,
            x=col,
            title=f"Distribution of {col}",
            template="plotly_white"
        )

        charts.append(fig)

    # Categorical column distribution
    for col in categorical_columns[:3]:

        counts = (
            df[col]
            .value_counts()
            .head(10)
            .reset_index()
        )

        counts.columns = [col, "Count"]

        fig = px.bar(
            counts,
            x=col,
            y="Count",
            title=f"Distribution of {col}",
            template="plotly_white"
        )

        charts.append(fig)

    # Correlation heatmap
    if len(numeric_columns) >= 2:

        correlation = df[numeric_columns].corr()

        fig = px.imshow(
            correlation,
            text_auto=True,
            title="Correlation Heatmap",
            color_continuous_scale="RdBu_r"
        )

        charts.append(fig)

    return charts