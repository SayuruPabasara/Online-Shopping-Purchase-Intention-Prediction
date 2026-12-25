import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import streamlit as st
from predict import predict_segment, segment_table
from purchase_predict import (
    MODEL_METADATA,
    VALID_MONTHS,
    VALID_VISITOR_TYPES,
    benchmark_table,
    predict_all_models,
    predict_purchase,
)

st.set_page_config(
    page_title="PurchaseSense — Prediction & Segmentation",
    page_icon="🛒",
    layout="wide",
)

st.title("🛒 PurchaseSense — Online Shopping Intelligence")
st.caption(
    "Interactive ML suite for the UCI Online Shoppers dataset (12,330 sessions): "
    "predict live purchase conversion with supervised models or classify visitors into K-Means behavioral personas."
)

tab_pred, tab_seg = st.tabs(
    ["🎯 Purchase Intention Prediction", "👥 Shopper Segment Finder (K-Means)"]
)

# =============================================================================
# TAB 1: SUPERVISED PURCHASE INTENTION PREDICTION
# =============================================================================
with tab_pred:
    st.subheader("Supervised Purchase Intention Predictor")
    st.write(
        "Estimate whether an active browsing session will convert into a purchase (`Revenue = True`) "
        "using **Random Forest**, **SVM**, or **Decision Tree**, or compare all three models side by side."
    )

    PRED_PRESETS = {
        "High-Intent Buyer": dict(
            pred_admin=3,
            pred_admin_d=85.0,
            pred_info=1,
            pred_info_d=20.0,
            pred_prod=35,
            pred_prod_d=1450.0,
            pred_bounce=0.005,
            pred_exit=0.018,
            pred_page_val=28.5,
            pred_special=0.0,
            pred_month="Nov",
            pred_visitor="Returning_Visitor",
            pred_weekend=False,
            pred_os=2,
            pred_browser=2,
            pred_region=1,
            pred_traffic=2,
        ),
        "Window Shopper": dict(
            pred_admin=1,
            pred_admin_d=35.0,
            pred_info=0,
            pred_info_d=0.0,
            pred_prod=18,
            pred_prod_d=620.0,
            pred_bounce=0.015,
            pred_exit=0.045,
            pred_page_val=0.0,
            pred_special=0.0,
            pred_month="May",
            pred_visitor="Returning_Visitor",
            pred_weekend=True,
            pred_os=2,
            pred_browser=2,
            pred_region=1,
            pred_traffic=2,
        ),
        "Bouncing Visitor": dict(
            pred_admin=0,
            pred_admin_d=0.0,
            pred_info=0,
            pred_info_d=0.0,
            pred_prod=2,
            pred_prod_d=30.0,
            pred_bounce=0.18,
            pred_exit=0.19,
            pred_page_val=0.0,
            pred_special=0.0,
            pred_month="May",
            pred_visitor="New_Visitor",
            pred_weekend=False,
            pred_os=2,
            pred_browser=2,
            pred_region=1,
            pred_traffic=3,
        ),
    }

    for k, v in PRED_PRESETS["High-Intent Buyer"].items():
        st.session_state.setdefault(k, v)

    def load_pred_preset(name: str):
        for k, v in PRED_PRESETS[name].items():
            st.session_state[k] = v

    top_left, top_right = st.columns([2, 3])
    with top_left:
        model_choice = st.selectbox(
            "Select Model",
            ["Compare All 3 Models", "Random Forest", "SVM", "Decision Tree"],
            key="pred_model_choice",
        )
    with top_right:
        st.write("Quick example sessions:")
        pb1, pb2, pb3 = st.columns(3)
        for col, name in zip((pb1, pb2, pb3), PRED_PRESETS):
            col.button(f"Load: {name}", on_click=load_pred_preset, args=(name,), width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        page_val = st.number_input("PageValues (strongest predictor)", 0.0, 400.0, step=1.0, key="pred_page_val")
        prod = st.number_input("ProductRelated pages", 0, 800, key="pred_prod")
        prod_d = st.number_input("ProductRelated duration (sec)", 0.0, 70000.0, step=10.0, key="pred_prod_d")
        month = st.selectbox("Month", VALID_MONTHS, key="pred_month")
    with c2:
        bounce = st.number_input("BounceRates", 0.0, 0.2, step=0.005, format="%.3f", key="pred_bounce")
        exit_r = st.number_input("ExitRates", 0.0, 0.2, step=0.005, format="%.3f", key="pred_exit")
        visitor = st.selectbox("VisitorType", VALID_VISITOR_TYPES, key="pred_visitor")
        weekend = st.checkbox("Weekend session", key="pred_weekend")
    with c3:
        admin = st.number_input("Administrative pages", 0, 50, key="pred_admin")
        admin_d = st.number_input("Administrative duration (sec)", 0.0, 4000.0, step=5.0, key="pred_admin_d")
        info = st.number_input("Informational pages", 0, 30, key="pred_info")
        info_d = st.number_input("Informational duration (sec)", 0.0, 3000.0, step=5.0, key="pred_info_d")
        special = st.selectbox(
            "SpecialDay closeness (0 = far, 1 = special day)",
            [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            key="pred_special",
        )

    with st.expander("Technical & Traffic Metadata (optional)"):
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            os_id = st.number_input("OperatingSystems (1–8)", 1, 8, key="pred_os")
        with t2:
            browser_id = st.number_input("Browser (1–13)", 1, 13, key="pred_browser")
        with t3:
            region_id = st.number_input("Region (1–9)", 1, 9, key="pred_region")
        with t4:
            traffic_id = st.number_input("TrafficType (1–20)", 1, 20, key="pred_traffic")

    session_features = {
        "Administrative": int(admin),
        "Administrative_Duration": float(admin_d),
        "Informational": int(info),
        "Informational_Duration": float(info_d),
        "ProductRelated": int(prod),
        "ProductRelated_Duration": float(prod_d),
        "BounceRates": float(bounce),
        "ExitRates": float(exit_r),
        "PageValues": float(page_val),
        "SpecialDay": float(special),
        "Month": month,
        "OperatingSystems": int(os_id),
        "Browser": int(browser_id),
        "Region": int(region_id),
        "TrafficType": int(traffic_id),
        "VisitorType": visitor,
        "Weekend": bool(weekend),
    }

    st.divider()

    if model_choice == "Compare All 3 Models":
        all_results = predict_all_models(session_features)
        buy_votes = sum(1 for r in all_results if r["prediction"])
        avg_prob = sum(r["probability"] for r in all_results) / len(all_results)

        if buy_votes >= 2:
            st.success(
                f"**Consensus: Purchase Likely** ({buy_votes}/3 models predict Purchase · "
                f"Mean probability: **{avg_prob * 100:.1f}%**)"
            )
        else:
            st.warning(
                f"**Consensus: No Purchase** ({3 - buy_votes}/3 models predict No Purchase · "
                f"Mean probability: **{avg_prob * 100:.1f}%**)"
            )

        m_cols = st.columns(3)
        for col, res in zip(m_cols, all_results):
            with col:
                st.metric(
                    label=res["model"],
                    value=res["prediction_label"],
                    delta=f"{res['probability'] * 100:.1f}% purchase prob.",
                )
                st.progress(min(max(res["probability"], 0.0), 1.0))
                st.caption(MODEL_METADATA[res["model"]]["tagline"])

        chart_df = pd.DataFrame(
            {
                "Model": [r["model"] for r in all_results],
                "Purchase Probability": [r["probability"] for r in all_results],
            }
        ).set_index("Model")
        st.bar_chart(chart_df)
    else:
        res = predict_purchase(session_features, model_name=model_choice)
        prob = res["probability"]
        if res["prediction"]:
            st.success(f"**{res['model']} Prediction: Purchase** ({prob * 100:.1f}% probability)")
        else:
            st.warning(f"**{res['model']} Prediction: No Purchase** ({prob * 100:.1f}% probability)")

        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Purchase Probability", f"{prob * 100:.1f}%", delta=res["prediction_label"])
        with r2:
            st.write("Probability gauge")
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(MODEL_METADATA[model_choice]["tagline"])

    with st.expander("Held-Out Test Set Benchmarks (N = 2,466)"):
        st.dataframe(benchmark_table(), hide_index=True, width="stretch")


# =============================================================================
# TAB 2: UNSUPERVISED K-MEANS SHOPPER SEGMENT FINDER
# =============================================================================
with tab_seg:
    st.subheader("K-Means Shopper Segment Finder")
    st.write(
        "Enter what a visitor did in one session. The K-Means model puts them in the **nearest of 3 shopper segments**. "
        "Most ordinary sessions land in *Casual browsers* (74% of training sessions), so use the example buttons to see the others."
    )

    SEG_PRESETS = {
        "Quick exit": dict(
            seg_admin=0, seg_admin_d=0.0, seg_info=0, seg_info_d=0.0,
            seg_prod=2, seg_prod_d=30.0, seg_bounce=0.18, seg_exit=0.19,
            seg_special=0.0, seg_page_val=0.0,
        ),
        "Casual browser": dict(
            seg_admin=2, seg_admin_d=60.0, seg_info=0, seg_info_d=0.0,
            seg_prod=20, seg_prod_d=700.0, seg_bounce=0.01, seg_exit=0.035,
            seg_special=0.0, seg_page_val=0.0,
        ),
        "Engaged shopper": dict(
            seg_admin=6, seg_admin_d=250.0, seg_info=2, seg_info_d=120.0,
            seg_prod=85, seg_prod_d=3500.0, seg_bounce=0.006, seg_exit=0.02,
            seg_special=0.0, seg_page_val=0.0,
        ),
    }
    for k, v in SEG_PRESETS["Casual browser"].items():
        st.session_state.setdefault(k, v)

    def load_seg_preset(name: str):
        for k, v in SEG_PRESETS[name].items():
            st.session_state[k] = v

    sb1, sb2, sb3 = st.columns(3)
    for col, name in zip((sb1, sb2, sb3), SEG_PRESETS):
        col.button("Load: " + name, on_click=load_seg_preset, args=(name,), width="stretch")

    sc1, sc2 = st.columns(2)
    with sc1:
        s_admin = st.number_input("Administrative pages viewed", 0, 50, key="seg_admin")
        s_admin_d = st.number_input("Time on administrative pages (seconds)", 0.0, 4000.0, key="seg_admin_d")
        s_info = st.number_input("Informational pages viewed", 0, 30, key="seg_info")
        s_info_d = st.number_input("Time on informational pages (seconds)", 0.0, 3000.0, key="seg_info_d")
        s_prod = st.number_input("Product pages viewed", 0, 800, key="seg_prod")
    with sc2:
        s_prod_d = st.number_input("Time on product pages (seconds)", 0.0, 70000.0, key="seg_prod_d")
        s_bounce = st.number_input("Bounce rate", 0.0, 0.2, step=0.005, format="%.3f", key="seg_bounce")
        s_exit = st.number_input("Exit rate", 0.0, 0.2, step=0.005, format="%.3f", key="seg_exit")
        s_special = st.selectbox(
            "Closeness to a special day (0 = far, 1 = the day)",
            [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            key="seg_special",
        )
        s_page_val = st.number_input("Page value (not used by this model)", 0.0, 400.0, key="seg_page_val")

    seg_res = predict_segment(
        {
            "Administrative": s_admin,
            "Administrative_Duration": s_admin_d,
            "Informational": s_info,
            "Informational_Duration": s_info_d,
            "ProductRelated": s_prod,
            "ProductRelated_Duration": s_prod_d,
            "BounceRates": s_bounce,
            "ExitRates": s_exit,
            "SpecialDay": s_special,
            "PageValues": s_page_val,
        }
    )
    st.divider()
    st.subheader(f"Segment: {seg_res['segment']}")
    st.metric(
        "Purchase rate of this segment (training data)",
        f"{seg_res['segment_training_purchase_rate'] * 100:.1f}%",
        delta=f"{(seg_res['segment_training_purchase_rate'] - seg_res['overall_purchase_rate']) * 100:+.1f} pts vs overall",
    )
    st.info(seg_res["advice"])

    st.write("**How close is this session to each segment?** (a high share for two segments = a borderline session)")
    st.bar_chart(pd.Series(seg_res["closeness"], name="closeness").sort_values())

    with st.expander("What does a typical session of each segment look like?"):
        st.dataframe(segment_table().round(3), width="stretch")
    st.caption(
        "Segments come from unsupervised K-Means; this is a segmentation tool, not a purchase predictor. "
        "Page value is ignored because the final model (V09) does not use it."
    )
