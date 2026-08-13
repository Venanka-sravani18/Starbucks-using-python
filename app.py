import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Starbucks Nutrition Dashboard",
    page_icon="☕",
    layout="wide"
)


# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------
st.title("☕ Starbucks Nutrition Analysis Dashboard")
st.write(
    "Interactive dashboard for cleaning, analyzing and visualizing "
    "the Starbucks nutrition dataset."
)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("starbucks.csv")
    return df


try:
    df = load_data()
except Exception as e:
    st.error("Could not load starbucks.csv")
    st.write(e)
    st.stop()


# Keep original copy
original_df = df.copy()


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
st.sidebar.header("⚙️ Dashboard Options")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Data Cleaning",
        "EDA",
        "Nutrition Analysis",
        "Outlier Analysis",
        "Data Table"
    ]
)


# ---------------------------------------------------------
# DATA CLEANING
# ---------------------------------------------------------

# Remove columns having less than 50% non-null values
threshold = len(df) * 0.5
df = df.dropna(thresh=threshold, axis=1)


# Clean column names
df.columns = (
    df.columns
    .str.lower()
    .str.replace(" ", "_")
)


# Convert important numeric columns
numeric_conversion_columns = [
    "_total_fat_(g)",
    "caffeine_(mg)",
    "vitamin_a_(%_dv)_",
    "vitamin_c_(%_dv)",
    "_calcium_(%_dv)_",
    "iron_(%_dv)_"
]


for col in numeric_conversion_columns:

    if col in df.columns:

        df[col] = (
            df[col]
            .astype(str)
            .str.replace("%", "", regex=False)
            .str.strip()
        )

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# ---------------------------------------------------------
# REMOVE DUPLICATES
# ---------------------------------------------------------
duplicates_before = df.duplicated().sum()

df = df.drop_duplicates()

duplicates_removed = duplicates_before - df.duplicated().sum()


# ---------------------------------------------------------
# NUMERIC COLUMNS
# ---------------------------------------------------------
numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()


# ---------------------------------------------------------
# MISSING VALUES
# ---------------------------------------------------------
missing_before = df.isnull().sum().sum()

for col in numeric_columns:
    df[col] = df[col].fillna(
        df[col].median()
    )

missing_after = df.isnull().sum().sum()


# ---------------------------------------------------------
# OUTLIER DETECTION
# ---------------------------------------------------------
outlier_counts = {}

for col in numeric_columns:

    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    outliers = (
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    )

    outlier_counts[col] = outliers.sum()


# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":

    st.header("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Original Rows",
            original_df.shape[0]
        )

    with col2:
        st.metric(
            "Cleaned Rows",
            df.shape[0]
        )

    with col3:
        st.metric(
            "Columns",
            df.shape[1]
        )

    with col4:
        st.metric(
            "Duplicates Removed",
            duplicates_removed
        )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Shape:**")
        st.write(df.shape)

        st.write("**Numeric Columns:**")
        st.write(numeric_columns)

    with col2:
        st.write("**Missing Values Before Cleaning:**")
        st.write(missing_before)

        st.write("**Missing Values After Cleaning:**")
        st.write(missing_after)


# ---------------------------------------------------------
# DATA CLEANING
# ---------------------------------------------------------
elif page == "Data Cleaning":

    st.header("🧹 Data Cleaning")

    st.subheader("1. Original Dataset")

    st.write(
        f"Rows: {original_df.shape[0]}"
    )

    st.write(
        f"Columns: {original_df.shape[1]}"
    )

    st.divider()

    st.subheader("2. Duplicate Rows")

    st.metric(
        "Duplicate Rows Removed",
        duplicates_removed
    )

    st.divider()

    st.subheader("3. Missing Values")

    cleaning_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(
        cleaning_df,
        use_container_width=True
    )

    st.divider()

    st.subheader("4. Numeric Columns")

    st.write(numeric_columns)

    st.divider()

    st.subheader("5. Cleaned Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )


# ---------------------------------------------------------
# EDA
# ---------------------------------------------------------
elif page == "EDA":

    st.header("📈 Exploratory Data Analysis")

    # -----------------------------------------
    # Calories Distribution
    # -----------------------------------------

    if "calories" in df.columns:

        st.subheader("1. Calories Distribution")

        fig = px.histogram(
            df,
            x="calories",
            nbins=20,
            title="Calories Distribution",
            labels={
                "calories": "Calories"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # -----------------------------------------
    # Sugar Distribution
    # -----------------------------------------

    if "_sugars_(g)" in df.columns:

        st.subheader("2. Sugar Distribution")

        fig = px.box(
            df,
            y="_sugars_(g)",
            title="Sugar Distribution and Outliers",
            labels={
                "_sugars_(g)": "Sugar (g)"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # -----------------------------------------
    # Calories vs Sugar
    # -----------------------------------------

    if (
        "calories" in df.columns
        and "_sugars_(g)" in df.columns
    ):

        st.subheader("3. Calories vs Sugar")

        fig = px.scatter(
            df,
            x="calories",
            y="_sugars_(g)",
            title="Calories vs Sugar",
            labels={
                "calories": "Calories",
                "_sugars_(g)": "Sugar (g)"
            },
            hover_data=df.columns
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ---------------------------------------------------------
# NUTRITION ANALYSIS
# ---------------------------------------------------------
elif page == "Nutrition Analysis":

    st.header("🥤 Nutrition Analysis")

    if len(numeric_columns) == 0:

        st.warning(
            "No numeric columns available."
        )

    else:

        selected_column = st.selectbox(
            "Select Nutrition Column",
            numeric_columns
        )

        st.subheader(
            f"Distribution of {selected_column}"
        )

        fig = px.histogram(
            df,
            x=selected_column,
            nbins=20,
            title=f"{selected_column} Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader(
            f"Box Plot - {selected_column}"
        )

        fig = px.box(
            df,
            y=selected_column,
            title=f"{selected_column} Box Plot"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ---------------------------------------------------------
# OUTLIER ANALYSIS
# ---------------------------------------------------------
elif page == "Outlier Analysis":

    st.header("🚨 Outlier Analysis")

    st.write(
        "Outliers are detected using the IQR method:"
    )

    st.code(
        """
IQR = Q3 - Q1

Lower Limit = Q1 - 1.5 × IQR
Upper Limit = Q3 + 1.5 × IQR
        """
    )

    # Outlier table

    outlier_df = pd.DataFrame(
        list(outlier_counts.items()),
        columns=[
            "Column",
            "Number of Outliers"
        ]
    )

    outlier_df = outlier_df.sort_values(
        "Number of Outliers",
        ascending=False
    )

    st.subheader("Outlier Summary")

    st.dataframe(
        outlier_df,
        use_container_width=True
    )

    st.divider()

    # Select column

    selected_column = st.selectbox(
        "Select Column",
        numeric_columns
    )

    # Box plot

    fig = px.box(
        df,
        y=selected_column,
        points="outliers",
        title=f"Outliers in {selected_column}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ---------------------------------------------------------
# DATA TABLE
# ---------------------------------------------------------
elif page == "Data Table":

    st.header("📋 Cleaned Starbucks Dataset")

    # Search
    search = st.text_input(
        "🔎 Search dataset"
    )

    display_df = df.copy()

    if search:

        mask = display_df.astype(str).apply(
            lambda x: x.str.contains(
                search,
                case=False,
                na=False
            )
        ).any(axis=1)

        display_df = display_df[mask]

    st.write(
        f"Showing {len(display_df)} rows"
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        height=600
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.sidebar.divider()

st.sidebar.info(
    "☕ Starbucks Nutrition Analysis\n\n"
    "Built using Python, Pandas, Plotly and Streamlit."
)