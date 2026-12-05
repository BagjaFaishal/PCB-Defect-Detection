"""Shared Streamlit reporting controls."""

import streamlit as st

from utils.reporting import ambiguous_pairs


def show_ambiguity(detections):
    pairs = ambiguous_pairs(detections)
    if not pairs.empty:
        st.warning(f"Potensi ambiguitas: {len(pairs)} pasangan box berbeda kelas "
                   "dengan IoU ≥ 0,50. Periksa secara visual; hasil model tidak diubah.")
        with st.expander("Lihat pasangan prediksi yang bertumpuk"):
            st.dataframe(pairs, hide_index=True, width="stretch")
            st.caption("Daftar dibatasi 200 pasangan. IoU tinggi tidak selalu berarti duplikat.")
