import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import pearsonr, spearmanr, bartlett, kruskal, levene, mannwhitneyu, normaltest, ttest_ind


from itertools import combinations
from pprint import pprint

import scikit_posthocs as sp
import pingouin as pg


import os
import shutil
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from collections import Counter


def harmonic_mean_multi(df, cols):
    """Равновзвешенное гармоническое среднее для K компонентов (аналог beta=1)."""
    vals = df[cols].to_numpy(dtype=float)
    k = vals.shape[1]

    # Если хотя бы один из компонентов равен 0 (или <= 0), гармоническое среднее равно 0.0
    has_zero = np.any(vals <= 0, axis=1)

    # Считаем K / sum(1 / x_i) безопасно для строк без нулей
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_sum = np.sum(1.0 / vals, axis=1)
        h_mean = np.where(has_zero, 0.0, k / inv_sum)

    return h_mean


def apply_arithmetic_mean(df, score_cols):
    """Вычисляет простое среднее арифметическое по заданным компонентам удобочитаемости."""
    return df[score_cols].to_numpy(dtype=float).mean(axis=1)


import numpy as np

def apply_geometric_exponential_penalty(
    df,
    score_cols,
    thresholds=None,
    weights=None,
    alpha=1.0,
    weighted_penalty=True,
):
    """Применяет экспоненциальный штраф через среднее геометрическое
    к композитному индексу удобочитаемости, если любой из компонентов падает ниже порога.
    """
    X = df[score_cols].to_numpy(dtype=float)
    k = X.shape[1]

    # Формируем векторы порогов и нормированных весов
    thresh_arr = (
        np.full(k, 25.0)
        if thresholds is None
        else np.array([thresholds[col] for col in score_cols], dtype=float)
    )
    w_arr = (
        np.full(k, 1.0 / k)
        if weights is None
        else np.array([weights[col] for col in score_cols], dtype=float)
    )
    w_arr = w_arr / w_arr.sum()

    # 1. Взвешенное базовое среднее
    base_average = np.sum(X * w_arr, axis=1)

    # 2. Векторизованный расчёт индивидуальных штрафов
    deficit = np.maximum(0.0, 1.0 - (X / thresh_arr))
    log_penalties = -alpha * (deficit ** 2)  # сразу считаем ln(pen), чтобы не делать exp -> log

    # 3. Общий штраф (взвешенное или равновзвешенное среднее геометрическое)
    if weighted_penalty:
        total_penalty = np.exp(np.sum(log_penalties * w_arr, axis=1))
    else:
        total_penalty = np.exp(np.mean(log_penalties, axis=1))

    return base_average * total_penalty


def plot_violin_with_means(
    df,
    y_col="final_readability_index",
    x_col="target",
    order=None,
    palette=None,
    title="Сравнение удобочитаемости текстов: Human vs AI",
    xlabel="Автор текста / Модель",
    ylabel="Индекс удобочитаемости",
    ylim=(-5, 115),
    save_path=None,
    figsize=(8, 6),
    dpi=150,
    verbose=True,
):
    """Строит violinplot с квартилями и выделенными средними значениями для любой метрики."""
    if order is None:
        order = ["human", "AI"]
    if palette is None:
        palette = {"human": "#3498db", "AI": "#9b59b6"}

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # 1. Violinplot с квантилями (без дублирования hue)
    sns.violinplot(
        x=x_col,
        y=y_col,
        data=df,
        order=order,
        palette=palette,
        inner="quartile",
        saturation=0.8,
        ax=ax,
    )

    # Безопасная настройка прозрачности для любой версии seaborn
    for collection in ax.collections:
        collection.set_alpha(0.75)

    # 2. Вычисляем средние строго в том же порядке, что и на оси X
    means = df.groupby(x_col)[y_col].mean().reindex(order)
    if verbose:
        print(f"Точные средние значения ({y_col}):")
        print(means.round(4))
        print()

    # 3. Наносим точки средних и подписи со смещением вправо от центральной оси
    for x, (label, mean_val) in enumerate(means.items()):
        ax.plot(
            x,
            mean_val,
            marker="o",
            markersize=9,
            markeredgecolor="white",
            markeredgewidth=1.2,
            color="#e74c3c",
            zorder=5,
            label="Среднее значение" if x == 0 else "",
        )
        ax.annotate(
            f"Среднее:\n{mean_val:.2f}",
            xy=(x, mean_val),
            xytext=(12, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10,
            weight="bold",
            color="#c0392b",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e74c3c", alpha=0.85),
            zorder=6,
        )

    ax.set_title(title, fontsize=13, pad=20, weight="bold", color="#2c3e50")
    ax.set_xlabel(xlabel, fontsize=12, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=11)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

    plt.show()
    return fig, ax


def plot_models_violin_by_median(
    df,
    y_col="final_readability_index",
    x_col="label",
    palette="Spectral",
    title="Сравнительный анализ распределения индекса удобочитаемости по моделям генерации",
    xlabel="Автор текста / Архитектура модели",
    ylabel="Индекс удобочитаемости",
    rotation=15,
    save_path=None,
    figsize=(11, 6),
    dpi=150,
    verbose=True,
):
    """Строит violinplot по моделям, упорядоченный по убыванию медианы, с отметками средних."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # 1. Порядок моделей на оси X по убыванию медианы
    group_order = (
        df.groupby(x_col)[y_col]
        .median()
        .sort_values(ascending=False)
        .index
    )

    # 2. Строим скрипичный график (без дублирования hue)
    sns.violinplot(
        data=df,
        x=x_col,
        y=y_col,
        order=group_order,
        palette=palette,
        inner="quartile",
        saturation=0.85,
        ax=ax,
    )

    # Безопасная настройка прозрачности скрипок для любой версии seaborn
    for collection in ax.collections:
        collection.set_alpha(0.65)

    # 3. Вычисляем средние значения строго в порядке group_order
    means = df.groupby(x_col)[y_col].mean().reindex(group_order)
    if verbose:
        print(f"Средние значения ({y_col}) в порядке убывания медианы:")
        print(means.round(4))
        print()

    # 4. Наносим маркеры средних значений и подписи поверх скрипок
    for x_coord, (label, mean_val) in enumerate(means.items()):
        ax.plot(
            x_coord,
            mean_val,
            marker="D",
            markersize=7,
            color="#e74c3c",
            markeredgecolor="black",
            markeredgewidth=0.9,
            zorder=5,
            label="Среднее значение" if x_coord == 0 else "",
        )

        ax.annotate(
            f"{mean_val:.2f}",
            xy=(x_coord, mean_val),
            xytext=(8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            weight="bold",
            color="#c0392b",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#e74c3c", alpha=0.85),
            zorder=6,
        )

    # 5. Оформление графического пространства
    ax.set_title(title, fontsize=13, pad=20, weight="bold", color="#2c3e50")
    ax.set_xlabel(xlabel, fontsize=11, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=11)

    y_min = min(-5, df[y_col].min() - 8)
    y_max = max(105, df[y_col].max() + 8)
    ax.set_ylim(y_min, y_max)

    plt.xticks(rotation=rotation, ha="right")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

    plt.show()
    return fig, ax


def plot_all_poles(models, features_used, df, fre_col="fre_oborneva", top_n=8, save_path="all_fa_poles_comparison.png"):
    """Строит сетку с горизонтальными barplot факторных нагрузок/весов и полюсами для всех групп."""
    sns.set_theme(style="whitegrid")
    group_names = list(models.keys())
    n_groups = len(group_names)

    ncols = 2
    nrows = (n_groups + 1) // 2
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 6.5 * nrows), dpi=150)
    axes = np.array(axes).flatten()

    for idx, group_name in enumerate(group_names):
        ax = axes[idx]
        model = models[group_name]
        cols = features_used[group_name]

        weights = pd.Series(model.components_[0], index=cols)
        top_pos = weights[weights > 0].sort_values(ascending=False).head(top_n)
        top_neg = weights[weights < 0].sort_values(ascending=True).head(top_n)

        df_plot = pd.concat([top_pos, top_neg]).to_frame(name="Weight")
        df_plot.index.name = "Feature"
        df_plot = df_plot.reset_index().drop_duplicates(subset=["Feature"])
        df_plot = df_plot.sort_values(by="Weight", ascending=False).reset_index(drop=True)

        palette = {
            feat: "#2ecc71" if w > 0 else "#e74c3c"
            for feat, w in zip(df_plot["Feature"], df_plot["Weight"])
        }

        sns.barplot(
            x="Weight",
            y="Feature",
            hue="Feature",
            data=df_plot,
            palette=palette,
            legend=False,
            ax=ax,
        )

        max_w = df_plot["Weight"].abs().max()
        offset = max_w * 0.03

        for i, row in enumerate(df_plot.itertuples()):
            if row.Weight >= 0:
                x_pos, ha = row.Weight + offset, "left"
            else:
                x_pos, ha = row.Weight - offset, "right"

            ax.text(
                x_pos,
                i,
                f"{row.Weight:+.3f}",
                va="center",
                ha=ha,
                fontsize=8.5,
                weight="bold",
                color="#2c3e50",
            )

        r_val, _ = pearsonr(df[group_name], df[fre_col])

        # Универсальная проверка: PCA или FactorAnalysis
        if hasattr(model, "explained_variance_ratio_"):
            var_exp = model.explained_variance_ratio_[0]
            label_prefix = "Компонента 1"
        else:
            var_exp = np.mean(model.components_[0] ** 2)
            label_prefix = "Фактор 1 (общ. дисперсия)"

        ax.set_title(
            f"{group_name}\n({label_prefix}: {var_exp:.1%} | r с Оборневой: {r_val:+.2f})",
            fontsize=12,
            pad=12,
            weight="bold",
            color="#2c3e50",
        )
        ax.set_xlabel("Нагрузка / вес признака", fontsize=10)
        ax.set_ylabel("")
        ax.axvline(0, color="#7f8c8d", linestyle="--", linewidth=1)
        ax.set_xlim(-max_w * 1.32, max_w * 1.32)

        # Плашки полюсов
        ax.text(
            0.97,
            0.04,
            "Упрощают →",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            color="#27ae60",
            weight="bold",
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="#2ecc71", boxstyle="round,pad=0.35"),
        )
        ax.text(
            0.03,
            0.96,
            "← Усложняют",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color="#c0392b",
            weight="bold",
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="#e74c3c", boxstyle="round,pad=0.35"),
        )

    for j in range(n_groups, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    
    
def plot_dispute_radar(
    df_cleaned,
    sample_ids,
    custom_labels=None,
    prefix=None,
    save_path="dispute_texts_radar.png",
):
    """Строит лепестковую диаграмму по 5 компонентам удобочитаемости для любых моделей (FA/PCA)."""
    if prefix is None:
        prefix = "fa" if "fa_lexical_norm" in df_cleaned.columns else "pca"

    cols = [
        "fre_norm",
        f"{prefix}_lexical_norm",
        f"{prefix}_verbal_norm",
        f"{prefix}_tree_depth_norm",
        f"{prefix}_subordination_norm",
    ]
    axis_labels = [
        "Поверхностная\nчитаемость (FRE)",
        "Лексика и\nноминативность",
        "Глагольность\nи актив",
        "Простота дерева\nзависимостей",
        "Простота связи\nи придаточных",
    ]

    # Ищем колонку итогового индекса для дефолтной подписи в легенде
    index_col = next(
        (c for c in ["readability_index", "final_readability_index", "readability_harmonic"] if c in df_cleaned.columns),
        None,
    )

    num_vars = len(cols)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9, 8.5), subplot_kw=dict(polar=True), dpi=300)

    palette = ["#e74c3c", "#f39c12", "#2980b9", "#16a085", "#8e44ad", "#2c3e50"]

    for i, text_id in enumerate(sample_ids):
        row = df_cleaned.loc[text_id]
        values = row[cols].astype(float).tolist()
        values += values[:1]

        if custom_labels and text_id in custom_labels:
            label = custom_labels[text_id]
        elif index_col is not None:
            label = f"ID {text_id} (Итог: {row[index_col]:.1f})"
        else:
            label = f"ID {text_id}"

        color = palette[i % len(palette)]

        ax.plot(angles, values, color=color, linewidth=2.3, label=label)
        ax.fill(angles, values, color=color, alpha=0.14)

    # Настройка осей, отступов подписей и сетки
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axis_labels, fontsize=10.5, weight="bold", color="#2c3e50")
    ax.tick_params(axis="x", pad=18)

    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25 (порог)", "50", "75", "100"], fontsize=8.5, color="#7f8c8d")
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.xaxis.grid(True, linestyle="-", alpha=0.4)

    # Круг критического порога штрафа (25)
    threshold_circle = [25.0] * (num_vars + 1)
    ax.plot(
        angles,
        threshold_circle,
        color="#7f8c8d",
        linestyle=":",
        linewidth=1.4,
        label="Критический порог штрафа (25 баллов)",
    )

    ax.set_title(
        f"Многомерные профили «спорных» текстов ({prefix.upper()})\n(0 — максимально сложно, 100 — максимально просто)",
        fontsize=12.5,
        weight="bold",
        color="#2c3e50",
        pad=32,
    )

    # Выносим легенду строго вниз под диаграмму
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#dcdde1",
        fontsize=9.5,
    )

    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.show()


def interpret_effect_size(val, metric="d"):
    """Текстовая интерпретация величины эффекта (по Коэну / Эвансу)."""
    v = abs(val)
    if metric == "d":  # Cohen's d
        if v < 0.2:
            return "пренебрежимо малый"
        elif v < 0.5:
            return "малый"
        elif v < 0.8:
            return "средний"
        return "большой"
    elif metric == "r":  # Rank-biserial r
        if v < 0.1:
            return "пренебрежимо малый"
        elif v < 0.3:
            return "малый"
        elif v < 0.5:
            return "средний"
        return "большой"
    elif metric == "eta2":  # Eta-squared / Epsilon-squared
        if v < 0.01:
            return "пренебрежимо малый"
        elif v < 0.06:
            return "малый"
        elif v < 0.14:
            return "средний"
        return "большой"


def calc_pairwise_effects(df, group_field, value_field, is_parametric=False):
    """Считает размер эффекта (Cohen's d или Rank-Biserial r) для всех пар групп."""
    groups = df[group_field].unique()
    rows = []
    for g1, g2 in combinations(groups, 2):
        x = df.loc[df[group_field] == g1, value_field].dropna().values
        y = df.loc[df[group_field] == g2, value_field].dropna().values

        if is_parametric:
            # Cohen's d (для неравных дисперсий)
            s_pooled = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
            eff = (np.mean(x) - np.mean(y)) / s_pooled if s_pooled > 0 else 0.0
            metric_name = "Cohen's d"
            interp = interpret_effect_size(eff, metric="d")
        else:
            # Rank-Biserial r через U-статистику Манна-Уитни
            u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
            eff = (2.0 * u_stat) / (len(x) * len(y)) - 1.0
            metric_name = "Rank-Biserial r"
            interp = interpret_effect_size(eff, metric="r")

        rows.append({
            "Группа 1": g1,
            "Группа 2": g2,
            "Разница средних": round(np.mean(x) - np.mean(y), 4),
            "Разница медиан": round(np.median(x) - np.median(y), 4),
            metric_name: round(eff, 4),
            "Интерпретация": interp,
        })
    return pd.DataFrame(rows)


def run_post_hoc_test(df, group_field, value_field, is_anova=False, alpha=0.05):
    if is_anova:
        tukey_result = pairwise_tukeyhsd(endog=df[value_field], groups=df[group_field], alpha=alpha)
        print(tukey_result)
    else:
        data_1 = df[[value_field, group_field]].copy()
        data_1.columns = ["value", "group"]
        posthoc_results = sp.posthoc_conover(
            data_1, val_col="value", group_col="group", p_adjust="bonferroni"
        )
        print("Post-Hoc Тест Коновера (Поправка Бонферрони, adjusted p-values):")
        print(posthoc_results.round(4))

    print("\nПопарные размеры эффектов (разница между группами):")
    eff_df = calc_pairwise_effects(df, group_field, value_field, is_parametric=is_anova)
    print(eff_df.to_string(index=False))


def calculate_anova_test(df, group_field, value_field, alpha=0.05):
    print("Описательная статистика по группам:")
    stats = df.groupby(group_field)[value_field].agg(["count", "mean", "std", "median", "min", "max"])
    print(stats.round(4))
    print()

    normaltest_results = {}
    for group_name, group_data in df.groupby(group_field):
        statistic, p_value = normaltest(group_data[value_field])
        normaltest_results[group_name] = {"statistic": statistic, "p_value": p_value}

    pval_cnts = sum(normaltest_results[group]["p_value"] < alpha for group in normaltest_results)
    print("Результаты (D'Agostino-Pearson):")
    pprint(normaltest_results)
    print()

    w_types_data = [group[value_field].values for _, group in df.groupby(group_field)]
    n_total = len(df)

    if pval_cnts > 1:
        stat_h, anova_pvalue = kruskal(*w_types_data)
        # Оценка эффекта для Крускала-Уоллиса: Эпсилон-квадрат (epsilon^2)
        eps_sq = stat_h / (n_total - 1)
        print(
            f"Тест Крускала: H = {stat_h:.4f}, p-value = {anova_pvalue:.4e} | "
            f"Размер эффекта epsilon^2 = {eps_sq:.4f} ({interpret_effect_size(eps_sq, 'eta2')})"
        )
        if anova_pvalue < alpha:
            print()
            run_post_hoc_test(df, group_field, value_field, is_anova=False, alpha=alpha)
    else:
        stat_b, pvalue = bartlett(*w_types_data)
        print(f"Тест Бартлетта: stats = {stat_b:.4f}, p-value = {pvalue:.4e}")
        if pvalue < alpha:
            aov_welch = pg.welch_anova(data=df, dv=value_field, between=group_field)
            print("Тест Уэлча (pingouin уже включает np2 — partial eta-squared):")
            print(aov_welch)
            if aov_welch["p-unc"].values[0] < alpha:
                print()
                run_post_hoc_test(df, group_field, value_field, is_anova=False, alpha=alpha)
        else:
            ols_formula = f"{value_field} ~ {group_field}"
            model = ols(ols_formula, data=df).fit()
            anova_table = sm.stats.anova_lm(model, typ=2)
            # Эта-квадрат (eta^2 = SS_between / SS_total)
            ss_between = anova_table["sum_sq"].iloc[0]
            ss_total = anova_table["sum_sq"].sum()
            eta_sq = ss_between / ss_total
            print("Результаты ANOVA:")
            print(anova_table)
            print(
                f"Размер эффекта eta^2 = {eta_sq:.4f} ({interpret_effect_size(eta_sq, 'eta2')})"
            )
            if anova_table["PR(>F)"].values[0] < alpha:
                print()
                run_post_hoc_test(df, group_field, value_field, is_anova=True, alpha=alpha)


def compare_groups_advanced(x, y, alpha=0.05):
    """Статистическое сравнение двух выборок + оценка размера эффекта (Cohen's d и Rank-Biserial r)."""
    x = np.asarray(x)
    y = np.asarray(y)

    print(f"Объем выборок: X = {len(x)}, Y = {len(y)}")
    print(f"Средние значения: X = {x.mean():.4f}, Y = {y.mean():.4f}")
    print(f"Медианы:          X = {np.median(x):.4f}, Y = {np.median(y):.4f}")
    print(f"Отклонения (стд): X = {x.std(ddof=1):.4f}, Y = {y.std(ddof=1):.4f}\n")

    # 1. Проверка на нормальность
    _, p_norm_x = normaltest(x)
    _, p_norm_y = normaltest(y)
    is_normal = (p_norm_x >= alpha) and (p_norm_y >= alpha)

    print("--- Проверка нормальности (D'Agostino-Pearson) ---")
    print(f"Выборка X: {'Нормальное' if p_norm_x >= alpha else 'Ненормальное'} (p = {p_norm_x:.4e})")
    print(f"Выборка Y: {'Нормальное' if p_norm_y >= alpha else 'Ненормальное'} (p = {p_norm_y:.4e})\n")

    # 2. Проверка равенства дисперсий
    _, p_levene = levene(x, y)
    equal_var = p_levene >= alpha
    print("--- Проверка равенства дисперсий (Тест Левена) ---")
    print(f"Дисперсии: {'равны' if equal_var else 'не равны'} (p-value = {p_levene:.4e})\n")

    # 3. Основной критерий + Размер эффекта
    print("--- Проверка различий и размер эффекта ---")
    # Считаем обе метрики эффекта для прозрачности
    s_pooled = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
    cohens_d = (x.mean() - y.mean()) / s_pooled if s_pooled > 0 else 0.0

    u_two, p_u_two = mannwhitneyu(x, y, alternative="two-sided")
    rank_biserial_r = (2.0 * u_two) / (len(x) * len(y)) - 1.0

    if not is_normal:
        print("Применяем непараметрический критерий Манна-Уитни (U-тест), т.к. нормальность нарушена.")
        p_two = p_u_two
        _, p_less = mannwhitneyu(x, y, alternative="less")
        _, p_greater = mannwhitneyu(x, y, alternative="greater")
        print(
            f"Основной размер эффекта (Rank-Biserial r): {rank_biserial_r:+.4f} "
            f"[{interpret_effect_size(rank_biserial_r, 'r')}]"
        )
        print(
            f"Дополнительно (Cohen's d):                 {cohens_d:+.4f} "
            f"[{interpret_effect_size(cohens_d, 'd')}]"
        )
    else:
        print(f"Применяем независимый Т-критерий Стьюдента (поправка Уэлча={not equal_var}).")
        _, p_two = ttest_ind(x, y, equal_var=equal_var, alternative="two-sided")
        _, p_less = ttest_ind(x, y, equal_var=equal_var, alternative="less")
        _, p_greater = ttest_ind(x, y, equal_var=equal_var, alternative="greater")
        print(
            f"Основной размер эффекта (Cohen's d):       {cohens_d:+.4f} "
            f"[{interpret_effect_size(cohens_d, 'd')}]"
        )
        print(
            f"Дополнительно (Rank-Biserial r):           {rank_biserial_r:+.4f} "
            f"[{interpret_effect_size(rank_biserial_r, 'r')}]"
        )

    print(f"\nДвусторонний тест (X != Y): p-value = {p_two:.4e}")
    if p_two < alpha:
        print("Результат статистически значим на двустороннем тесте!")
    else:
        print("Статистически значимых различий между средними НЕ обнаружено.")

    print(f"Односторонний тест (X < Y) : p-value = {p_less:.4e}")
    print(f"Односторонний тест (X > Y) : p-value = {p_greater:.4e}")
