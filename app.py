import copy
import io
import time
from typing import Dict, List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import data
import llm_engine

st.set_page_config(
    page_title="Лабораторна робота №6",
    layout="wide",
    initial_sidebar_state="expanded"
)

def init_session_state():
    if "knowledge_base" not in st.session_state:
        st.session_state.knowledge_base = copy.deepcopy(data.DEFAULT_KNOWLEDGE_BASE)

    if "test_dataset" not in st.session_state:
        st.session_state.test_dataset = copy.deepcopy(data.DEFAULT_TEST_DATASET)

    if "few_shot_examples" not in st.session_state:
        st.session_state.few_shot_examples = copy.deepcopy(data.DEFAULT_FEW_SHOT_EXAMPLES)

    if "zero_shot_prompt" not in st.session_state:
        st.session_state.zero_shot_prompt = llm_engine.DEFAULT_ZERO_SHOT_PROMPT

    if "rag_prompt" not in st.session_state:
        st.session_state.rag_prompt = llm_engine.DEFAULT_RAG_PROMPT

    if "criteria_scores" not in st.session_state:
        st.session_state.criteria_scores = copy.deepcopy(data.DEFAULT_CRITERIA_SCORES)

    if "experiment_df" not in st.session_state:
        st.session_state.experiment_df = None

    if "experiment_metrics" not in st.session_state:
        st.session_state.experiment_metrics = None

init_session_state()

with st.sidebar:
    st.markdown("### Налаштування LLM")
    
    execution_mode = st.radio(
        "Режим роботи моделі:",
        ["Локальний Mock-режим (автономний)", "Google Gemini API (gemini-2.5-flash)"],
        index=0,
        help="У Mock-режимі використовується евристична симуляція класифікації без потреби у ключах та доступі до мережі."
    )
    use_mock = "Mock-режим" in execution_mode

    api_key = ""
    if not use_mock:
        api_key = st.text_input(
            "Введіть Google Gemini API Key:",
            type="password",
            placeholder="AIzaSy...",
            help="Ключ можна отримати в Google AI Studio"
        )
        if api_key:
            st.success("API-ключ збережено")
        else:
            st.warning("Потрібно ввести ключ або увімкнути Mock-режим")
    else:
        st.info("Локальний Mock-режим активний")

    st.markdown("---")
    st.markdown("### Категорії класифікації:")
    st.markdown(
        """
        - `програмування`
        - `штучний інтелект`
        - `бази даних`
        - `комп'ютерні мережі`
        """
    )

    st.markdown("---")
    if st.button("Скинути всі дані до початкових", use_container_width=True):
        st.session_state.knowledge_base = copy.deepcopy(data.DEFAULT_KNOWLEDGE_BASE)
        st.session_state.test_dataset = copy.deepcopy(data.DEFAULT_TEST_DATASET)
        st.session_state.few_shot_examples = copy.deepcopy(data.DEFAULT_FEW_SHOT_EXAMPLES)
        st.session_state.zero_shot_prompt = llm_engine.DEFAULT_ZERO_SHOT_PROMPT
        st.session_state.rag_prompt = llm_engine.DEFAULT_RAG_PROMPT
        st.session_state.criteria_scores = copy.deepcopy(data.DEFAULT_CRITERIA_SCORES)
        st.session_state.experiment_df = None
        st.session_state.experiment_metrics = None
        st.rerun()

    st.caption("Лабораторна робота №6. Порівняння Prompt Engineering, RAG та Fine-tuning")

st.title("Порівняння підходів: Prompt Engineering, RAG та Fine-tuning")
st.markdown(
    "Дослідження та порівняльний аналіз трьох підходів до використання мовних моделей "
    "на прикладі класифікації технічних навчальних текстів за 4 напрямками."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Задача та База знань",
    "2. Налаштування 3-х підходів",
    "3. Експеримент і Метрики",
    "4. Оцінювання критеріїв та Кейси"
])

with tab1:
    st.header("Вкладка 1: Постановка задачі та База знань (Завдання 1 та 3)")

    col_t1_left, col_t1_right = st.columns([1, 1], gap="large")

    with col_t1_left:
        st.subheader("1.1. Опис задачі класифікації")
        st.markdown(
            """
            **Мета роботи:** Порівняти точність та особливості трьох підходів при вирішенні задачі 
            багатокласової класифікації навчальних IT-текстів за 4 категоріями:
            1. **програмування**: алгоритми, структури даних, ООП, патерни проектування, мови програмування.
            2. **штучний інтелект**: машинне навчання, глибокі нейромережі, оптимізація, NLP, комп'ютерний зір.
            3. **бази даних**: SQL/NoSQL, транзакції ACID, індексація, нормалізація, оптимізація запитів.
            4. **комп'ютерні мережі**: моделі OSI та TCP/IP, протоколи передачі даних, маршрутизація, адресація.
            """
        )

        st.subheader("1.2. База знань для RAG (4 документи)")
        st.caption("Ці фрагменти використовуються ретривером для формування контексту підходу RAG.")

        for category_name in data.CATEGORIES:
            with st.expander(f"Довідка: {category_name}", expanded=False):
                current_doc = st.session_state.knowledge_base.get(category_name, "")
                updated_doc = st.text_area(
                    f"Зміст документа для '{category_name}':",
                    value=current_doc,
                    height=140,
                    key=f"kb_edit_{category_name}"
                )
                if updated_doc != current_doc:
                    st.session_state.knowledge_base[category_name] = updated_doc

    with col_t1_right:
        st.subheader("1.3. Тестовий датасет (Ground Truth)")
        st.markdown(f"Розмір вибірки: **{len(st.session_state.test_dataset)} прикладів**")

        df_preview = pd.DataFrame(st.session_state.test_dataset)
        st.dataframe(
            df_preview[["id", "category", "text"]].rename(
                columns={"id": "ID", "category": "Категорія (Ground Truth)", "text": "Текст фрагмента"}
            ),
            use_container_width=True,
            height=280
        )

        st.markdown("#### Додати власний тестовий приклад")
        with st.form("add_test_sample_form", clear_on_submit=True):
            new_sample_text = st.text_area(
                "Текст прикладу:",
                placeholder="Введіть навчальний текст для класифікації..."
            )
            new_sample_cat = st.selectbox("Правильна категорія (Ground Truth):", data.CATEGORIES)
            submit_add = st.form_submit_button("Додати до вибірки")

            if submit_add:
                if new_sample_text.strip():
                    new_id = len(st.session_state.test_dataset) + 1
                    st.session_state.test_dataset.append({
                        "id": new_id,
                        "text": new_sample_text.strip(),
                        "category": new_sample_cat
                    })
                    st.success(f"Приклад #{new_id} додано.")
                    st.rerun()
                else:
                    st.error("Текст не може бути порожнім.")

with tab2:
    st.header("Вкладка 2: Налаштування трьох підходів")
    st.markdown(
        "Конфігурація системних промтів, параметрів пошуку для RAG та навчальних прикладів для Few-shot."
    )

    col_p1, col_p2, col_p3 = st.columns(3, gap="medium")

    with col_p1:
        st.subheader("1. Prompt Engineering")
        st.markdown("**Тип:** Zero-shot prompting")
        st.info("Використовує тільки інструкцію без прикладів та без додаткового контексту.")

        zero_prompt_input = st.text_area(
            "Шаблон промту ({text} замінюється на вхідний фрагмент):",
            value=st.session_state.zero_shot_prompt,
            height=300,
            key="edit_zero_shot_prompt"
        )
        st.session_state.zero_shot_prompt = zero_prompt_input

        st.caption("Формат відповіді обмежено однією назвою категорії.")

    with col_p2:
        st.subheader("2. RAG (Retrieval-Augmented)")
        st.markdown("**Тип:** TF-IDF + Cosine Similarity")
        st.info("Ретривер знаходить найбільш подібний документ з бази знань і передає його як {context}.")

        rag_prompt_input = st.text_area(
            "Шаблон RAG-промту ({context} та {text}):",
            value=st.session_state.rag_prompt,
            height=300,
            key="edit_rag_prompt"
        )
        st.session_state.rag_prompt = rag_prompt_input

        st.caption("Модель спирається на знайдений фрагмент бази знань.")

    with col_p3:
        st.subheader("3. Імітація Fine-tuning")
        st.markdown("**Тип:** Few-shot In-context Learning")
        st.info("Імітація донавчання за допомогою фіксованого набору розмічених прикладів (по 2 на категорію).")

        st.markdown(f"Кількість прикладів: **{len(st.session_state.few_shot_examples)}**")
        
        fs_df = pd.DataFrame(st.session_state.few_shot_examples)
        st.dataframe(
            fs_df.rename(columns={"category": "Категорія", "text": "Приклад"}),
            use_container_width=True,
            height=300
        )

        st.caption("Модель отримує демонстраційні пари перед основним запитом.")

    st.markdown("---")

    st.subheader("Перевірка одного тексту на трьох підходах")
    test_single_text = st.text_input(
        "Введіть текст для тестування:",
        value="Рекурсивний алгоритм Quicksort використовує стратегію розділяй і володарюй та оптимізований стек викликів."
    )

    if st.button("Протестувати всі 3 підходи на цьому тексті"):
        with st.spinner("Виконується класифікація..."):
            res_pe = llm_engine.run_classification(
                text=test_single_text,
                approach="Prompt Engineering",
                api_key=api_key,
                use_mock=use_mock,
                knowledge_base=st.session_state.knowledge_base,
                few_shot_examples=st.session_state.few_shot_examples,
                custom_zero_shot_prompt=st.session_state.zero_shot_prompt
            )

            res_rag = llm_engine.run_classification(
                text=test_single_text,
                approach="RAG",
                api_key=api_key,
                use_mock=use_mock,
                knowledge_base=st.session_state.knowledge_base,
                few_shot_examples=st.session_state.few_shot_examples,
                custom_rag_prompt=st.session_state.rag_prompt
            )

            res_ft = llm_engine.run_classification(
                text=test_single_text,
                approach="Fine-tuning",
                api_key=api_key,
                use_mock=use_mock,
                knowledge_base=st.session_state.knowledge_base,
                few_shot_examples=st.session_state.few_shot_examples
            )

        col_res1, col_res2, col_res3 = st.columns(3)
        with col_res1:
            st.metric("Prompt Engineering", res_pe["predicted_category"], f"{res_pe['latency_sec']} с")
            with st.expander("Промт"):
                st.code(res_pe["prompt_used"], language="markdown")

        with col_res2:
            st.metric("RAG", res_rag["predicted_category"], f"{res_rag['latency_sec']} с")
            if res_rag["rag_info"]:
                st.caption(
                    f"Знайдено: {res_rag['rag_info']['retrieved_category']} "
                    f"(Score: {res_rag['rag_info']['similarity_score']})"
                )
            with st.expander("Промт та знайдений контекст"):
                st.code(res_rag["prompt_used"], language="markdown")

        with col_res3:
            st.metric("Імітація Fine-tuning", res_ft["predicted_category"], f"{res_ft['latency_sec']} с")
            with st.expander("Промт з прикладами"):
                st.code(res_ft["prompt_used"], language="markdown")

with tab3:
    st.header("Вкладка 3: Порівняльний експеримент та розрахунок метрик (Завдання 5)")
    st.markdown(
        "Прогін тестового набору даних через кожен із підходів, оцінка правильності відповідей "
        "та розрахунок точності класифікації."
    )

    st.markdown(
        r"""
        **Формула розрахунку точності:**
        $$\text{Accuracy} = \frac{N_{\text{correct}}}{N_{\text{total}}} \cdot 100\%$$
        """
    )

    start_experiment = st.button("Запустити експеримент на всіх тестових даних")

    if start_experiment:
        dataset = st.session_state.test_dataset
        total_samples = len(dataset)
        
        results_list = []
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        for idx, item in enumerate(dataset, start=1):
            sample_text = item["text"]
            ground_truth = item["category"]

            status_text.text(f"Обробка {idx}/{total_samples}: {sample_text[:45]}...")

            res_pe = llm_engine.run_classification(
                text=sample_text,
                approach="Prompt Engineering",
                api_key=api_key,
                use_mock=use_mock,
                knowledge_base=st.session_state.knowledge_base,
                few_shot_examples=st.session_state.few_shot_examples,
                custom_zero_shot_prompt=st.session_state.zero_shot_prompt
            )

            res_rag = llm_engine.run_classification(
                text=sample_text,
                approach="RAG",
                api_key=api_key,
                use_mock=use_mock,
                knowledge_base=st.session_state.knowledge_base,
                few_shot_examples=st.session_state.few_shot_examples,
                custom_rag_prompt=st.session_state.rag_prompt
            )

            res_ft = llm_engine.run_classification(
                text=sample_text,
                approach="Fine-tuning",
                api_key=api_key,
                use_mock=use_mock,
                knowledge_base=st.session_state.knowledge_base,
                few_shot_examples=st.session_state.few_shot_examples
            )

            results_list.append({
                "№": item["id"],
                "Вхідні дані": sample_text,
                "Правильна відповідь": ground_truth,
                "Prompt Engineering": res_pe["predicted_category"],
                "RAG": res_rag["predicted_category"],
                "Імітація Fine-tuning": res_ft["predicted_category"],
                "_pe_correct": res_pe["predicted_category"] == ground_truth,
                "_rag_correct": res_rag["predicted_category"] == ground_truth,
                "_ft_correct": res_ft["predicted_category"] == ground_truth,
                "_pe_lat": res_pe["latency_sec"],
                "_rag_lat": res_rag["latency_sec"],
                "_ft_lat": res_ft["latency_sec"]
            })

            progress_bar.progress(idx / total_samples)

        status_text.success("Експеримент завершено.")
        time.sleep(0.3)

        res_df = pd.DataFrame(results_list)
        st.session_state.experiment_df = res_df

        n_total = len(res_df)
        n_pe = res_df["_pe_correct"].sum()
        n_rag = res_df["_rag_correct"].sum()
        n_ft = res_df["_ft_correct"].sum()

        acc_pe = (n_pe / n_total) * 100.0 if n_total > 0 else 0.0
        acc_rag = (n_rag / n_total) * 100.0 if n_total > 0 else 0.0
        acc_ft = (n_ft / n_total) * 100.0 if n_total > 0 else 0.0

        st.session_state.experiment_metrics = {
            "total": n_total,
            "pe": {"correct": n_pe, "accuracy": round(acc_pe, 1), "avg_lat": round(res_df["_pe_lat"].mean(), 3)},
            "rag": {"correct": n_rag, "accuracy": round(acc_rag, 1), "avg_lat": round(res_df["_rag_lat"].mean(), 3)},
            "ft": {"correct": n_ft, "accuracy": round(acc_ft, 1), "avg_lat": round(res_df["_ft_lat"].mean(), 3)}
        }

    if st.session_state.experiment_df is not None:
        df = st.session_state.experiment_df
        metrics = st.session_state.experiment_metrics

        st.markdown("### Таблиця результатів експерименту")

        def highlight_answers(row):
            styles = [''] * len(row)
            gt = row["Правильна відповідь"]
            cols = ["Prompt Engineering", "RAG", "Імітація Fine-tuning"]
            for col_name in cols:
                col_idx = row.index.get_loc(col_name)
                val = row[col_name]
                if val == gt:
                    styles[col_idx] = 'background-color: #d1e7dd; color: #0f5132; font-weight: bold;'
                else:
                    styles[col_idx] = 'background-color: #f8d7da; color: #842029; font-weight: bold;'
            return styles

        display_cols = ["№", "Вхідні дані", "Правильна відповідь", "Prompt Engineering", "RAG", "Імітація Fine-tuning"]
        styled_df = df[display_cols].style.apply(highlight_answers, axis=1)

        st.dataframe(styled_df, use_container_width=True, height=380)

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Всього тестів", f"{metrics['total']} шт")
        with col_m2:
            st.metric(
                "Prompt Engineering",
                f"{metrics['pe']['accuracy']}%",
                f"{metrics['pe']['correct']}/{metrics['total']} правильних"
            )
        with col_m3:
            st.metric(
                "RAG",
                f"{metrics['rag']['accuracy']}%",
                f"{metrics['rag']['correct']}/{metrics['total']} правильних"
            )
        with col_m4:
            st.metric(
                "Імітація Fine-tuning",
                f"{metrics['ft']['accuracy']}%",
                f"{metrics['ft']['correct']}/{metrics['total']} правильних"
            )

        st.markdown("### Порівняння точності (Accuracy, %)")
        chart_data = pd.DataFrame({
            "Підхід": ["Prompt Engineering", "RAG", "Імітація Fine-tuning"],
            "Точність (Accuracy, %)": [metrics['pe']['accuracy'], metrics['rag']['accuracy'], metrics['ft']['accuracy']]
        })

        chart = alt.Chart(chart_data).mark_bar(size=60).encode(
            x=alt.X("Підхід:N", title="Підхід", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Точність (Accuracy, %):Q", title="Точність (%)", scale=alt.Scale(domain=[0, 105])),
            color=alt.Color(
                "Підхід:N",
                scale=alt.Scale(
                    domain=["Prompt Engineering", "RAG", "Імітація Fine-tuning"],
                    range=["#2563eb", "#059669", "#7c3aed"]
                ),
                legend=None
            ),
            tooltip=["Підхід", "Точність (Accuracy, %)"]
        ).properties(height=300)

        text = chart.mark_text(
            align='center',
            baseline='bottom',
            dy=-5,
            fontSize=13,
            fontWeight='bold'
        ).encode(
            text='Точність (Accuracy, %):Q'
        )

        st.altair_chart(chart + text, use_container_width=True)

        st.markdown("### Експорт результатів для звіту")
        col_dl_csv, col_dl_md = st.columns(2)

        with col_dl_csv:
            csv_buffer = io.StringIO()
            df[display_cols].to_csv(csv_buffer, index=False, encoding="utf-8-sig")
            st.download_button(
                label="Завантажити таблицю результатів (CSV)",
                data=csv_buffer.getvalue(),
                file_name="lab6_experiment_results.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col_dl_md:
            try:
                table_md = df[display_cols].to_markdown(index=False)
            except Exception:
                headers = display_cols
                sep = ["---"] * len(headers)
                rows = [
                    "| " + " | ".join(str(row[c]) for c in headers) + " |"
                    for _, row in df[display_cols].iterrows()
                ]
                table_md = "| " + " | ".join(headers) + " |\n| " + " | ".join(sep) + " |\n" + "\n".join(rows)

            md_lines = [
                "# Звіт з експерименту: Порівняння Prompt Engineering, RAG та Fine-tuning",
                f"\nКількість тестових прикладів: {metrics['total']}",
                f"- Prompt Engineering Accuracy: {metrics['pe']['accuracy']}% ({metrics['pe']['correct']}/{metrics['total']})",
                f"- RAG Accuracy: {metrics['rag']['accuracy']}% ({metrics['rag']['correct']}/{metrics['total']})",
                f"- Fine-tuning (Few-shot) Accuracy: {metrics['ft']['accuracy']}% ({metrics['ft']['correct']}/{metrics['total']})",
                "\n## Таблиця результатів класифікації:\n",
                table_md,
                "\n\n## Висновки:",
                f"1. Підхід RAG показав точність {metrics['rag']['accuracy']}%, що демонструє користь контексту з бази знань.",
                f"2. Підхід Fine-tuning досяг точності {metrics['ft']['accuracy']}% за рахунок прикладів у запиті.",
                f"3. Підхід Prompt Engineering показав точність {metrics['pe']['accuracy']}% без використання додаткових даних."
            ]
            md_report = "\n".join(md_lines)

            st.download_button(
                label="Завантажити звіт (Markdown)",
                data=md_report,
                file_name="lab6_report.md",
                mime="text/markdown",
                use_container_width=True
            )
    else:
        st.info("Натисніть кнопку вище для запуску експерименту.")

with tab4:
    st.header("Вкладка 4: Оцінювання критеріїв та практичні кейси (Завдання 6 та 8)")

    st.subheader("4.1. Матриця критеріїв (шкала від 1 до 5)")
    st.markdown("Оцінка кожного підходу за основними параметрами впровадження.")

    crit_cols = st.columns(3, gap="medium")
    approaches_list = ["Prompt Engineering", "RAG", "Fine-tuning"]

    for i, app_name in enumerate(approaches_list):
        with crit_cols[i]:
            st.markdown(f"#### {app_name}")
            scores = st.session_state.criteria_scores[app_name]
            
            for crit in data.EVALUATION_CRITERIA:
                k = crit["key"]
                new_val = st.slider(
                    f"{crit['name']}:",
                    min_value=1.0,
                    max_value=5.0,
                    value=float(scores[k]),
                    step=0.1,
                    key=f"slider_{app_name}_{k}",
                    help=crit["desc"]
                )
                st.session_state.criteria_scores[app_name][k] = new_val

            avg_score = np.mean(list(st.session_state.criteria_scores[app_name].values()))
            st.metric(f"Середній бал ({app_name})", f"{avg_score:.2f} / 5.0")

    st.markdown("#### Зведена таблиця оцінок")
    criteria_table_data = []
    for crit in data.EVALUATION_CRITERIA:
        k = crit["key"]
        row = {
            "Критерій": crit["name"],
            "Опис": crit["desc"],
            "Prompt Engineering": st.session_state.criteria_scores["Prompt Engineering"][k],
            "RAG": st.session_state.criteria_scores["RAG"][k],
            "Fine-tuning": st.session_state.criteria_scores["Fine-tuning"][k]
        }
        criteria_table_data.append(row)

    crit_df = pd.DataFrame(criteria_table_data)
    st.dataframe(crit_df, use_container_width=True)

    melted_crit = crit_df.melt(
        id_vars=["Критерій"],
        value_vars=["Prompt Engineering", "RAG", "Fine-tuning"],
        var_name="Підхід",
        value_name="Оцінка"
    )

    crit_chart = alt.Chart(melted_crit).mark_bar().encode(
        x=alt.X("Критерій:N", title="Критерій", axis=alt.Axis(labelAngle=-20)),
        y=alt.Y("Оцінка:Q", title="Бал", scale=alt.Scale(domain=[0, 5.5])),
        color=alt.Color(
            "Підхід:N",
            scale=alt.Scale(
                domain=["Prompt Engineering", "RAG", "Fine-tuning"],
                range=["#2563eb", "#059669", "#7c3aed"]
            )
        ),
        xOffset="Підхід:N",
        tooltip=["Критерій", "Підхід", "Оцінка"]
    ).properties(height=320)

    st.altair_chart(crit_chart, use_container_width=True)

    st.markdown("---")

    st.subheader("4.2. Практичні ситуації (Завдання 8)")
    st.markdown("Вибір оптимального підходу під типові задачі розробки.")

    for case in data.PRACTICAL_CASES:
        with st.container(border=True):
            st.markdown(f"### {case['title']}")
            st.markdown(f"**Опис:** {case['description']}")

            user_choice = st.radio(
                "Оберіть оптимальний підхід:",
                case["options"],
                key=f"case_radio_{case['id']}"
            )

            if st.button("Перевірити вибір", key=f"btn_check_case_{case['id']}"):
                if user_choice == case["correct"]:
                    st.success(f"Правильно. Оптимальний підхід: {case['correct']}.")
                else:
                    st.error(f"Неправильно. Ви обрали {user_choice}, але оптимальним є {case['correct']}.")

                st.markdown("#### Обґрунтування:")
                st.info(case["explanation"])
