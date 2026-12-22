
import streamlit as st
import pandas as pd
from pathlib import Path
from agent import ask_agent


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Universal AI Data Analyst",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Universal AI Data Analyst Agent")
st.write(
    "Upload a CSV or Excel dataset, explore its information, "
    "view charts, and ask questions using AI."
)


# --------------------------------------------------
# HELPER FUNCTION: DETECT DATE COLUMNS
# --------------------------------------------------

def detect_date_columns(data):

    date_columns = []

    for column in data.columns:

        if pd.api.types.is_datetime64_any_dtype(data[column]):
            date_columns.append(column)
            continue

        if data[column].dtype == "object":

            non_null_values = data[column].dropna()

            if len(non_null_values) == 0:
                continue

            sample = non_null_values.head(1000)

            try:
                converted = pd.to_datetime(
                    sample,
                    errors="coerce"
                )

                valid_ratio = converted.notna().mean()

                if valid_ratio >= 0.80:
                    data[column] = pd.to_datetime(
                        data[column],
                        errors="coerce"
                    )
                    date_columns.append(column)

            except Exception:
                continue

    return date_columns


# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------

st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)


# --------------------------------------------------
# READ DATASET
# --------------------------------------------------

try:

    if uploaded_file is not None:

        file_extension = Path(uploaded_file.name).suffix.lower()

        if file_extension == ".csv":

            try:
                df = pd.read_csv(
                    uploaded_file,
                    encoding="utf-8"
                )

            except UnicodeDecodeError:

                uploaded_file.seek(0)

                df = pd.read_csv(
                    uploaded_file,
                    encoding="cp1252"
                )

        elif file_extension == ".xlsx":

            df = pd.read_excel(uploaded_file)

    else:

        default_path = (
            Path(__file__).resolve().parent
            / "sales_bi_agent_dataset.csv"
        )

        if not default_path.exists():

            st.warning(
                "No dataset uploaded. Please upload a CSV or Excel file."
            )
            st.stop()

        df = pd.read_csv(default_path)


except Exception as error:

    st.error(f"Unable to read the dataset: {error}")
    st.stop()


# --------------------------------------------------
# BASIC DATA VALIDATION
# --------------------------------------------------

if df.empty:

    st.error("The uploaded dataset is empty.")
    st.stop()

if len(df.columns) == 0:

    st.error("The uploaded dataset has no columns.")
    st.stop()


# Remove accidental spaces from column names
df.columns = df.columns.astype(str).str.strip()

# Detect and convert date columns
date_columns = detect_date_columns(df)

# Identify numeric columns
numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

# Identify categorical columns
categorical_columns = [
    column
    for column in df.columns
    if column not in numeric_columns
    and column not in date_columns
]


st.success(
    f"Dataset loaded successfully: {len(df):,} rows "
    f"and {len(df.columns):,} columns."
)


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.header("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Rows",
    f"{len(df):,}"
)

col2.metric(
    "Total Columns",
    f"{len(df.columns):,}"
)

col3.metric(
    "Numeric Columns",
    f"{len(numeric_columns):,}"
)

col4.metric(
    "Missing Values",
    f"{df.isnull().sum().sum():,}"
)


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

with st.expander("View Dataset Information"):

    info_df = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": [
            str(df[column].dtype)
            for column in df.columns
        ],
        "Missing Values": [
            int(df[column].isnull().sum())
            for column in df.columns
        ],
        "Unique Values": [
            int(df[column].nunique())
            for column in df.columns
        ]
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )


# --------------------------------------------------
# DATA FILTERS
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.header("Dataset Filters")

filtered_df = df.copy()

# Only show manageable categorical filters
filterable_columns = [
    column
    for column in categorical_columns
    if df[column].nunique() <= 50
    and df[column].nunique() > 1
]

for column in filterable_columns:

    available_values = sorted(
        df[column].dropna().unique().tolist(),
        key=lambda value: str(value)
    )

    selected_values = st.sidebar.multiselect(
        f"Filter by {column}",
        options=available_values,
        default=available_values
    )

    if len(selected_values) < len(available_values):

        filtered_df = filtered_df[
            filtered_df[column].isin(selected_values)
            | filtered_df[column].isna()
        ]


st.sidebar.write(
    f"Filtered records: {len(filtered_df):,}"
)


# --------------------------------------------------
# FILTERED DATASET OVERVIEW
# --------------------------------------------------

st.header("2. Filtered Dataset")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Filtered Rows",
    f"{len(filtered_df):,}"
)

col2.metric(
    "Filtered Columns",
    f"{len(filtered_df.columns):,}"
)

col3.metric(
    "Duplicate Rows",
    f"{filtered_df.duplicated().sum():,}"
)


if filtered_df.empty:

    st.warning(
        "No records match the selected filters. "
        "Change your filters to continue."
    )
    st.stop()


# --------------------------------------------------
# DYNAMIC CHARTS
# --------------------------------------------------

st.header("3. Data Visualization")

if numeric_columns and categorical_columns:

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        selected_group_column = st.selectbox(
            "Select a category column",
            categorical_columns
        )

    with chart_col2:

        selected_metric_column = st.selectbox(
            "Select a numeric column",
            numeric_columns
        )

    operation = st.selectbox(
        "Choose calculation",
        ["sum", "mean", "count", "max", "min"]
    )

    try:

        grouped_data = filtered_df.groupby(
            selected_group_column,
            dropna=False
        )[selected_metric_column]

        if operation == "sum":
            chart_data = grouped_data.sum()

        elif operation == "mean":
            chart_data = grouped_data.mean()

        elif operation == "count":
            chart_data = grouped_data.count()

        elif operation == "max":
            chart_data = grouped_data.max()

        else:
            chart_data = grouped_data.min()

        chart_data = chart_data.sort_values(
            ascending=False
        )

        st.subheader(
            f"{operation.title()} of {selected_metric_column} "
            f"by {selected_group_column}"
        )

        st.bar_chart(chart_data)

    except Exception as error:

        st.error(f"Unable to create chart: {error}")


elif numeric_columns:

    st.info(
        "This dataset has numeric columns but no suitable "
        "categorical columns for a group comparison."
    )

    selected_metric = st.selectbox(
        "Select a numeric column to explore",
        numeric_columns
    )

    st.bar_chart(
        filtered_df[selected_metric].dropna()
    )


else:

    st.info(
        "No numeric columns were detected. "
        "Upload a dataset containing numeric values "
        "to create comparison charts."
    )


# --------------------------------------------------
# DATE-BASED CHART
# --------------------------------------------------

if date_columns and numeric_columns:

    st.subheader("Date-Based Analysis")

    date_col1, date_col2 = st.columns(2)

    with date_col1:

        selected_date_column = st.selectbox(
            "Select date column",
            date_columns
        )

    with date_col2:

        selected_date_metric = st.selectbox(
            "Select numeric column",
            numeric_columns,
            key="date_metric"
        )

    date_data = filtered_df.dropna(
        subset=[
            selected_date_column,
            selected_date_metric
        ]
    ).copy()

    if not date_data.empty:

        date_data = date_data.sort_values(
            selected_date_column
        )

        date_chart = date_data.set_index(
            selected_date_column
        )[selected_date_metric]

        st.line_chart(date_chart)

    else:

        st.info("No valid date and numeric values are available.")


# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------

st.header("4. Dataset Preview")

st.dataframe(
    filtered_df.head(100),
    use_container_width=True
)

st.caption(
    "Showing up to the first 100 rows."
)


# --------------------------------------------------
# DOWNLOAD FILTERED DATASET
# --------------------------------------------------

st.download_button(
    label="Download Filtered Dataset",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="filtered_dataset.csv",
    mime="text/csv"
)


# --------------------------------------------------
# AI DATA ANALYST AGENT
# --------------------------------------------------

st.divider()

st.header("5. Ask the AI Data Analyst Agent")

st.write(
    "Ask questions about your uploaded dataset in normal English."
)

question = st.text_input(
    "Enter your question",
    placeholder="Example: What is the average value of the salary column?"
)

if st.button("Analyze Question"):

    if not question.strip():

        st.warning("Please enter a question.")

    elif filtered_df.empty:

        st.warning("No data available for analysis.")

    else:

        with st.spinner("AI agent is analyzing your dataset..."):

            answer = ask_agent(
                question,
                filtered_df
            )

            st.session_state["ai_answer"] = answer


if "ai_answer" in st.session_state:

    st.subheader("AI Analysis Result")

    st.write(
        st.session_state["ai_answer"]
    )


# --------------------------------------------------
# DATA QUALITY REPORT
# --------------------------------------------------

st.divider()

st.header("6. Data Quality Report")

quality_col1, quality_col2 = st.columns(2)

with quality_col1:

    st.subheader("Missing Values")

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": [
            int(df[column].isnull().sum())
            for column in df.columns
        ]
    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )

with quality_col2:

    st.subheader("Data Quality Summary")

    st.write(
        f"**Total Records:** {len(df):,}"
    )

    st.write(
        f"**Duplicate Records:** {df.duplicated().sum():,}"
    )

    st.write(
        f"**Total Missing Values:** {df.isnull().sum().sum():,}"
    )

    st.write(
        f"**Complete Records:** {df.dropna().shape[0]:,}"
    )
