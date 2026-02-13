#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def coerce_numeric_candidates(df, threshold=0.8):
    """Convierte a numéricas columnas 'object' si >= threshold de los valores son convertibles."""
    df2 = df.copy()
    obj_cols = df2.select_dtypes(include=["object"]).columns
    for c in obj_cols:
        coerced = pd.to_numeric(df2[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
        if coerced.notna().mean() >= threshold:
            df2[c] = coerced
    return df2

def detect_variable_types(df):
    """Detecta variables numéricas y categóricas."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return numeric, categorical

def auto_select_vars(df, n_num, n_cat):
    """Selecciona automáticamente n_num numéricas y n_cat categóricas."""
    numeric, categorical = detect_variable_types(df)
    categorical = sorted(categorical, key=lambda c: df[c].nunique())
    return numeric[:n_num], categorical[:n_cat]

def detect_outliers_iqr(series, multiplier=1.5):
    """Detecta outliers usando la regla 1.5×IQR."""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers_mask = (series < lower_bound) | (series > upper_bound)
    outliers = series[outliers_mask]
    
    return {
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'n_outliers': len(outliers),
        'pct_outliers': (len(outliers) / len(series.dropna()) * 100) if len(series.dropna()) > 0 else 0
    }

def main():
    parser = argparse.ArgumentParser(description="TP - Parte 1: Análisis Exploratorio de Datos")
    parser.add_argument("--input", required=True, help="Ruta al archivo CSV de entrada")
    parser.add_argument("--output-dir", required=True, help="Directorio de salida para resultados")
    parser.add_argument("--num-vars", nargs="+", default=None, help="Variables cuantitativas a analizar")
    parser.add_argument("--cat-vars", nargs="+", default=None, help="Variables cualitativas a analizar")
    args = parser.parse_args()

    # Leer y preparar datos
    df = pd.read_csv(args.input)
    df = coerce_numeric_candidates(df)

    # Seleccionar variables
    if args.num_vars is None or args.cat_vars is None:
        num_vars, cat_vars = auto_select_vars(df, 3, 2)
        print(f"Variables auto-seleccionadas:")
        print(f"  Numéricas: {num_vars}")
        print(f"  Categóricas: {cat_vars}")
    else:
        num_vars = args.num_vars
        cat_vars = args.cat_vars

    # Crear directorios
    output = Path(args.output_dir)
    (output / "figuras").mkdir(parents=True, exist_ok=True)
    (output / "tablas").mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60)
    print("PARTE 1: ANÁLISIS EXPLORATORIO DE DATOS")
    print("="*60 + "\n")

    # =========================================================================
    # 1. DESCRIPCIÓN INICIAL DEL DATASET
    # =========================================================================
    with open(output / "01_descripcion_dataset.txt", "w", encoding="utf-8") as f:
        f.write("1. DESCRIPCIÓN INICIAL DEL DATASET\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Número de observaciones: {len(df)}\n")
        f.write(f"Número de variables: {len(df.columns)}\n\n")
        
        f.write(f"VARIABLES CUANTITATIVAS ({len(num_vars)}):\n")
        for i, var in enumerate(num_vars, 1):
            f.write(f"  {i}. {var} (tipo: {df[var].dtype})\n")
        
        f.write(f"\nVARIABLES CUALITATIVAS ({len(cat_vars)}):\n")
        for i, var in enumerate(cat_vars, 1):
            f.write(f"  {i}. {var} ({df[var].nunique()} categorías)\n")

    # =========================================================================
    # 2. CALIDAD DE DATOS
    # =========================================================================
    # Valores faltantes
    missing = df.isna().sum().to_frame("missing_count")
    missing["missing_pct"] = (missing["missing_count"] / len(df) * 100).round(2)
    missing = missing.sort_values("missing_count", ascending=False)
    missing.to_csv(output / "tablas" / "02_missing_values.csv")
    
    # Duplicados
    n_duplicates = df.duplicated().sum()
    
    with open(output / "02_calidad_datos.txt", "w", encoding="utf-8") as f:
        f.write("2. CALIDAD DE DATOS\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("A) VALORES FALTANTES\n\n")
        if missing["missing_count"].sum() == 0:
            f.write("✓ No se detectaron valores faltantes.\n\n")
        else:
            f.write(f"Total de valores faltantes: {missing['missing_count'].sum()}\n\n")
            for var, row in missing[missing["missing_count"] > 0].iterrows():
                f.write(f"  • {var}: {int(row['missing_count'])} ({row['missing_pct']:.2f}%)\n")
            
            f.write("\nEstrategias propuestas:\n")
            f.write("  - Imputación por media/mediana (variables numéricas, <5% faltantes)\n")
            f.write("  - Imputación por moda (variables categóricas, <5% faltantes)\n")
            f.write("  - Eliminación de filas (variables con >20% faltantes)\n\n")
        
        f.write("B) FILAS DUPLICADAS\n\n")
        f.write(f"Número de filas duplicadas: {n_duplicates} ({(n_duplicates/len(df)*100):.2f}%)\n")
        if n_duplicates > 0:
            f.write("\nRecomendación: Validar con la fuente de datos original.\n")

    # =========================================================================
    # 3. ESTADÍSTICAS DESCRIPTIVAS
    # =========================================================================
    # Numéricas
    stats = df[num_vars].describe()
    stats.to_csv(output / "tablas" / "03_estadisticas_cuantitativas.csv")
    
    # Categóricas
    for c in cat_vars:
        freq = df[c].value_counts(dropna=False).to_frame("frecuencia")
        freq["porcentaje"] = (freq["frecuencia"] / freq["frecuencia"].sum() * 100).round(2)
        freq.to_csv(output / "tablas" / f"03_frecuencias_{c}.csv")

    # =========================================================================
    # 4. VISUALIZACIONES
    # =========================================================================
    # Histogramas y boxplots simples
    for var in num_vars:
        data = df[var].dropna()
        
        # Histograma
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(data, bins="auto", edgecolor="black", alpha=0.7)
        ax.axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {data.mean():.2f}')
        ax.axvline(data.median(), color='green', linestyle='--', linewidth=2, label=f'Mediana: {data.median():.2f}')
        ax.set_xlabel(var)
        ax.set_ylabel("Frecuencia")
        ax.set_title(f"Histograma: {var}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / "figuras" / f"04_hist_{var}.png", dpi=150)
        plt.close(fig)
        
        # Boxplot
        fig, ax = plt.subplots(figsize=(8, 6))
        bp = ax.boxplot(data, vert=True, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        ax.set_ylabel(var)
        ax.set_title(f"Boxplot: {var}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / "figuras" / f"04_box_{var}.png", dpi=150)
        plt.close(fig)
    
    # Gráficos combinados (segmentados por categórica)
    for num_var in num_vars:
        cat_var = cat_vars[0]
        
        # Histograma segmentado
        fig, ax = plt.subplots(figsize=(12, 6))
        categories = df[cat_var].value_counts().head(6).index
        df_filtered = df[df[cat_var].isin(categories)]
        
        for cat in categories:
            data_cat = df_filtered[df_filtered[cat_var] == cat][num_var].dropna()
            ax.hist(data_cat, bins=15, alpha=0.5, label=str(cat), edgecolor='black')
        
        ax.set_xlabel(num_var)
        ax.set_ylabel("Frecuencia")
        ax.set_title(f"{num_var} por {cat_var}")
        ax.legend(title=cat_var)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / "figuras" / f"04_hist_{num_var}_por_{cat_var}.png", dpi=150)
        plt.close(fig)
        
        # Boxplot segmentado
        fig, ax = plt.subplots(figsize=(12, 6))
        df_filtered.boxplot(column=num_var, by=cat_var, ax=ax)
        ax.set_xlabel(cat_var)
        ax.set_ylabel(num_var)
        ax.set_title(f"{num_var} por {cat_var}")
        plt.suptitle("")
        plt.xticks(rotation=45, ha='right')
        fig.tight_layout()
        fig.savefig(output / "figuras" / f"04_box_{num_var}_por_{cat_var}.png", dpi=150)
        plt.close(fig)

    # =========================================================================
    # 5. DETECCIÓN DE OUTLIERS
    # =========================================================================
    outlier_summary = []
    
    with open(output / "05_outliers.txt", "w", encoding="utf-8") as f:
        f.write("5. DETECCIÓN DE OUTLIERS (Regla 1.5×IQR)\n")
        f.write("=" * 60 + "\n\n")
        
        for var in num_vars:
            data = df[var].dropna()
            outlier_info = detect_outliers_iqr(data)
            
            f.write(f"Variable: {var}\n")
            f.write(f"  Q1 = {outlier_info['Q1']:.4f}\n")
            f.write(f"  Q3 = {outlier_info['Q3']:.4f}\n")
            f.write(f"  IQR = {outlier_info['IQR']:.4f}\n")
            f.write(f"  Límite inferior = {outlier_info['lower_bound']:.4f}\n")
            f.write(f"  Límite superior = {outlier_info['upper_bound']:.4f}\n")
            f.write(f"  Outliers detectados: {outlier_info['n_outliers']} ({outlier_info['pct_outliers']:.2f}%)\n\n")
            
            outlier_summary.append({
                'variable': var,
                'n_outliers': outlier_info['n_outliers'],
                'pct_outliers': outlier_info['pct_outliers'],
                'lower_bound': outlier_info['lower_bound'],
                'upper_bound': outlier_info['upper_bound']
            })
        
        f.write("DECISIÓN TOMADA:\n")
        f.write("Se conservan los outliers detectados. Razones:\n")
        f.write("  • No hay evidencia clara de errores de medición\n")
        f.write("  • Podrían representar casos legítimos de interés\n")
        f.write("  • La eliminación automática podría sesgar el análisis\n")
    
    pd.DataFrame(outlier_summary).to_csv(output / "tablas" / "05_outliers_resumen.csv", index=False)

    # =========================================================================
    # 6. CONCLUSIÓN EXPLORATORIA (Plantilla para completar)
    # =========================================================================
    with open(output / "06_conclusion_exploratoria.txt", "w", encoding="utf-8") as f:
        f.write("6. CONCLUSIÓN EXPLORATORIA\n")
        f.write("=" * 60 + "\n\n")
        f.write("INSTRUCCIONES: Redactar 3 párrafos respondiendo:\n\n")
        f.write("Párrafo 1: ¿Qué variables parecen más relevantes o interesantes?\n")
        f.write("  Observar coeficientes de variación, outliers, distribuciones.\n\n")
        f.write("Párrafo 2: ¿Qué problemas de calidad de datos existen?\n")
        f.write("  Mencionar valores faltantes, duplicados, outliers detectados.\n\n")
        f.write("Párrafo 3: ¿Qué relaciones iniciales sugieren las gráficas?\n")
        f.write("  Comentar diferencias entre grupos, asimetrías, patrones observados.\n")

    print("\n✅ Parte 1 completada")
    print(f"📂 Resultados en: {output.absolute()}\n")

if __name__ == "__main__":
    main()