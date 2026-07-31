"""Score a whole discharge cohort from an uploaded CSV."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from predict import predict_frame
from ui import base_record, sample_csv, validate_upload

st.title("Cohort scoring")
st.caption(
    "Upload a discharge list to rank it by readmission risk and decide who gets "
    "the limited transitional-care slots."
)

with st.container(border=True):
    st.markdown("**Required columns**")
    st.caption(
        f"The CSV must use the original dataset schema — {len(base_record())} columns, "
        "the same ones `data/raw/diabetic_data.csv` provides."
    )
    st.download_button(
        "Download a sample CSV",
        data=sample_csv(),
        file_name="sample_encounters.csv",
        mime="text/csv",
        icon=":material/download:",
    )

upload = st.file_uploader("Encounter CSV", type=["csv"], label_visibility="collapsed")

if upload is None:
    st.info("Upload a CSV to begin, or download the sample above to see the format.",
            icon=":material/upload_file:")
    st.stop()

try:
    frame = validate_upload(pd.read_csv(upload))
except ValueError as error:
    st.error(str(error), icon=":material/error:")
    st.stop()
except Exception as error:  # noqa: BLE001
    st.error(f"Could not read that file: {error}", icon=":material/error:")
    st.stop()

scored = predict_frame(frame)
results = pd.concat([frame.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
results = results.sort_values("readmission_probability", ascending=False).reset_index(drop=True)

flagged = int(results["flagged"].sum())
with st.container(horizontal=True):
    st.metric("Encounters scored", f"{len(results):,}", border=True)
    st.metric("Flagged for follow-up", f"{flagged:,}",
              delta=f"{flagged / len(results):.0%} of cohort",
              delta_color="off", border=True)
    st.metric("Mean risk", f"{results['readmission_probability'].mean():.1%}", border=True)
    st.metric("High-risk band",
              f"{int((results['risk_band'] == 'High').sum()):,}", border=True)

st.caption("Sorted by risk, so the top of the table is the intervention list.")

with st.container(border=True):
    st.subheader("Ranked cohort")
    preview = ["age", "gender", "time_in_hospital", "number_inpatient",
               "number_emergency", "readmission_probability", "risk_band",
               "flagged", "recommended_action"]
    display = results[[c for c in preview if c in results.columns]]
    st.dataframe(
        display,
        hide_index=True,
        height=420,
        column_config={
            "readmission_probability": st.column_config.ProgressColumn(
                "Risk", min_value=0.0, max_value=1.0, format="%.1f%%"),
            "flagged": st.column_config.CheckboxColumn("Flagged"),
            "risk_band": st.column_config.TextColumn("Band"),
            "age": "Age band",
            "time_in_hospital": "LOS (days)",
            "number_inpatient": "Prior inpatient",
            "number_emergency": "Prior ED",
            "recommended_action": "Recommended action",
        },
    )
    st.download_button(
        "Download scored cohort",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="scored_cohort.csv",
        mime="text/csv",
        icon=":material/download:",
        type="primary",
    )

left, right = st.columns(2)

with left:
    with st.container(border=True):
        st.subheader("Risk distribution")
        histogram = (
            alt.Chart(results)
            .mark_bar(cornerRadius=2, color="#2563eb")
            .encode(
                x=alt.X("readmission_probability:Q", bin=alt.Bin(maxbins=24),
                        title="Predicted risk", axis=alt.Axis(format="%")),
                y=alt.Y("count()", title="Encounters"),
                tooltip=[alt.Tooltip("count()", title="Encounters")],
            )
            .properties(height=240)
        )
        st.altair_chart(histogram, width="stretch")

with right:
    with st.container(border=True):
        st.subheader("Risk bands")
        order = ["Low", "Moderate", "Elevated", "High"]
        counts = (
            results["risk_band"].value_counts()
            .reindex(order, fill_value=0)
            .rename_axis("band").reset_index(name="encounters")
        )
        bars = (
            alt.Chart(counts)
            .mark_bar(cornerRadius=3)
            .encode(
                x=alt.X("encounters:Q", title="Encounters"),
                y=alt.Y("band:N", sort=order, title=None),
                color=alt.Color("band:N", sort=order, legend=None,
                                scale=alt.Scale(domain=order,
                                                range=["#10b981", "#3b82f6",
                                                       "#f59e0b", "#dc2626"])),
                tooltip=["band:N", "encounters:Q"],
            )
            .properties(height=240)
        )
        st.altair_chart(bars, width="stretch")
