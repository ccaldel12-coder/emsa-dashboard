import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.title("EMSA Excelencia Operacional: Análisis de Perforación por Proyecto")

debug = st.checkbox("Modo debug")

file = st.file_uploader("Sube tu Excel: BBDD Metros Diarios", type=["xlsx"])

if file:

    xls = pd.ExcelFile(file)
    hojas = xls.sheet_names

    hoja = st.selectbox("Selecciona proyecto", hojas)

    # 🔥 reset seguro por cambio de proyecto
    if "last_hoja" not in st.session_state:
        st.session_state.last_hoja = None

    if st.session_state.last_hoja != hoja:
        st.session_state.last_hoja = hoja
        st.rerun()

    df = pd.read_excel(file, sheet_name=hoja)
    df.columns = df.columns.astype(str).str.strip().str.upper()

    required = ['FECHA', 'MAQUINA', 'METROS_REAL']
    for col in required:
        if col not in df.columns:
            st.error(f"Falta columna: {col}")
            st.stop()

    df['FECHA'] = pd.to_datetime(df['FECHA'], errors='coerce')
    df['METROS_REAL'] = pd.to_numeric(df['METROS_REAL'], errors='coerce')
    df['MAQUINA'] = df['MAQUINA'].astype(str).str.strip()

    df = df.dropna(subset=['MAQUINA'])

    maquinas = st.multiselect(
        "Selecciona máquinas",
        sorted(df['MAQUINA'].unique()),
        default=sorted(df['MAQUINA'].unique())[:3]
    )

    if not maquinas:
        st.stop()

    # ==========================
    # JACKKNIFE
    # ==========================
    st.subheader("Mapa de Variabilidad de perforación")
    def jackknife_means(data):
        if len(data) < 3:
            return None
        n = len(data)
        return np.array([np.mean(np.delete(data, i)) for i in range(n)])

    resultados = {}

    for m in maquinas:
        grupo = df[df['MAQUINA'] == m]
        metros = grupo['METROS_REAL'].dropna().values

        jk = jackknife_means(metros)
        if jk is not None:
            resultados[m] = jk

    if resultados:

        labels = list(resultados.keys())
        data_plot = list(resultados.values())

        variabilidad = [np.std(jk) for jk in data_plot]

        low = np.percentile(variabilidad, 33)
        high = np.percentile(variabilidad, 66)

        colors = [
            'green' if v <= low else 'yellow' if v <= high else 'red'
            for v in variabilidad
        ]

        fig, ax = plt.subplots(figsize=(11,6))

        box = ax.boxplot(data_plot, patch_artist=True, labels=labels)

        for patch, c in zip(box['boxes'], colors):
            patch.set_facecolor(c)

        means = [np.mean(jk) for jk in data_plot]
        ax.scatter(range(1, len(means)+1), means, color='black')

        for i, m in enumerate(means):
            ax.text(i+1, m, f"{m:.1f}", ha='center')

        # 🔥 LEYENDA FUERA DEL GRÁFICO (CORREGIDO)
        legend_box = [
            mpatches.Patch(color='green', label='Baja variabilidad'),
            mpatches.Patch(color='yellow', label='Media variabilidad'),
            mpatches.Patch(color='red', label='Alta variabilidad')
        ]

        ax.legend(
            handles=legend_box,
            loc='center left',
            bbox_to_anchor=(1.02, 0.5),
            frameon=False
        )

        ax.set_title("Confiabilidad Jackknife")
        ax.set_ylabel("Promedio de Metros")

        fig.subplots_adjust(right=0.75)

        st.pyplot(fig, bbox_inches="tight")

    else:
        st.warning("Sin datos suficientes para el gráfico")

    # ==========================
    # MTBF / MTTR
    # ==========================

    st.subheader("Indicadores de Confiabilidad")

    df['FALLA'] = df['METROS_REAL'] == 0

    mtbf_dict = {}
    mttr_dict = {}

    for m in maquinas:

        grupo = df[df['MAQUINA'] == m].copy()
        grupo = grupo.sort_values('FECHA').dropna(subset=['FECHA'])

        if len(grupo) < 2:
            continue

        grupo['CAMBIO'] = grupo['FALLA'].ne(grupo['FALLA'].shift())
        grupos = grupo.groupby(grupo['CAMBIO'].cumsum())

        op, fail = [], []

        for _, g in grupos:
            if g['FALLA'].iloc[0]:
                fail.append(len(g))
            else:
                op.append(len(g))

        mtbf_dict[m] = np.mean(op) if op else 0
        mttr_dict[m] = np.mean(fail) if fail else 0

        st.write(f"{m} → MTBF: {mtbf_dict[m]:.2f} | MTTR: {mttr_dict[m]:.2f}")

    # ==========================
    # MAPA MTBF vs MTTR
    # ==========================

    st.subheader("Mapa de Confiabilidad Jack - Knife(MTBF vs MTTR)")

    if mtbf_dict and mttr_dict:

        fig2, ax2 = plt.subplots(figsize=(9,6))

        mtbf_vals = list(mtbf_dict.values())
        mttr_vals = list(mttr_dict.values())
        labels = list(mtbf_dict.keys())

        mtbf_mean = np.mean(mtbf_vals)
        mttr_mean = np.mean(mttr_vals)

        colors = []

        for x, y in zip(mtbf_vals, mttr_vals):

            # 🔵 Crónico (bajo-bajo)
            if x < mtbf_mean and y < mttr_mean:
                colors.append('blue')

            # 🟢 Normal (alto MTBF, bajo MTTR)
            elif x >= mtbf_mean and y < mttr_mean:
                colors.append('green')

            # 🔴 Crítico (alto-alto)
            elif x >= mtbf_mean and y >= mttr_mean:
                colors.append('red')

            # 🟡 Agudo (bajo MTBF, alto MTTR)
            else:
                colors.append('yellow')

        ax2.scatter(mtbf_vals, mttr_vals, c=colors, s=120)

        for i, txt in enumerate(labels):
            ax2.annotate(txt, (mtbf_vals[i], mttr_vals[i]))

        ax2.axvline(mtbf_mean, linestyle='--', color='black')
        ax2.axhline(mttr_mean, linestyle='--', color='black')

        legend2 = [
            mpatches.Patch(color='blue', label='Crónico'),
            mpatches.Patch(color='green', label='Normal'),
            mpatches.Patch(color='red', label='Crítico'),
            mpatches.Patch(color='yellow', label='Agudo')
        ]

        ax2.legend(
            handles=legend2,
            loc='center left',
            bbox_to_anchor=(1.05, 0.5)
        )

        ax2.set_xlabel("MTBF (días)")
        ax2.set_ylabel("MTTR (días)")
        ax2.set_title("Mapa de Confiabilidad Jack-Knife")
        ax2.grid(True, linestyle='--', alpha=0.5)

        fig2.subplots_adjust(right=0.75)

        st.pyplot(fig2, bbox_inches="tight")

    else:
        st.warning("Sin datos suficientes para MTBF vs MTTR")