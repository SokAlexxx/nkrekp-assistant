"""Streamlit-чат НКРЕКП-асистента.

    streamlit run app.py

Ключ ANTHROPIC_API_KEY: локально — у файлі .env, на хостингу — у st.secrets.
Індекс Chroma (data/index/) і модель ембедінгів завантажуються один раз через st.cache_resource.
На чистому клоні (Streamlit Community Cloud) індексу немає: він будується з data/chunks/*.jsonl
при першому старті; так само — якщо чанки змінились.
В індекс застосунку йдуть лише акти mvp_group зі змінної INDEX_GROUPS (типово sprint1; all — усі 23).
"""

from __future__ import annotations

import logging

import streamlit as st

from src import index, rag, ui

for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "sentence_transformers"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


@st.cache_resource(show_spinner="Завантаження моделі ембедінгів…")
def load_embed_model():
    return index.get_embed_model()


@st.cache_resource(show_spinner="Будую індекс…")
def load_index():
    client = index.get_client()
    ui.ensure_index(client, load_embed_model, act_ids=ui.deploy_act_ids())
    return client


@st.cache_resource
def load_llm_client(api_key: str):
    return rag.get_client(api_key)


@st.cache_resource
def load_role_options():
    markets = ui.indexed_markets(index.get_collection(load_index()))
    return ui.role_options(markets)


def render_result(r: dict) -> None:
    if r.get("error"):
        st.error(f"Не вдалося отримати відповідь: {r['error']}")
    if r.get("confirmed"):
        st.markdown(r["answer"])
    else:
        st.warning(rag.NOT_CONFIRMED)
    if r.get("missing"):
        st.caption(f"Чого бракує в джерелах: {r['missing']}")

    claims = r.get("claims") or []
    if claims:
        st.markdown("**Цитати**")
        for c in claims:
            st.markdown(ui.citation_md(c))

    acts = r.get("acts") or []
    if acts:
        st.markdown("**Акти, на які посилається відповідь**")
        for a in acts:
            st.markdown(ui.act_caption(a))
            if a.get("future_warning"):
                st.warning(a["future_warning"], icon="⚠️")

    if r.get("chunks"):
        with st.expander(f"Знайдені фрагменти (топ-{len(r['chunks'])})"):
            st.markdown(ui.found_chunks_md(r["chunks"]))
    st.caption(f"{ui.ATTRIBUTION_MD} · {rag.DISCLAIMER}")


def main() -> None:
    st.set_page_config(page_title="НКРЕКП-асистент", page_icon="⚡", layout="centered")
    st.title("НКРЕКП-асистент")
    st.caption(
        "Відповіді лише за пунктами актів НКРЕКП з бази — з дослівною цитатою, номером пункту "
        "й датою редакції. **Не є юридичною консультацією.**"
    )

    options = load_role_options()
    with st.sidebar:
        label = st.selectbox("Ваша роль (вид діяльності)", list(options), key="role")
        st.caption("Пошук іде по актах цієї ролі та актах, що стосуються всіх учасників ринку.")
        if st.button("Очистити чат"):
            st.session_state.history = []
        st.divider()
        st.markdown(ui.ATTRIBUTION_MD)
        st.caption("Не є юридичною консультацією. Перевіряйте норму за посиланням на пункт акта.")

    history = st.session_state.setdefault("history", [])
    for item in history:
        with st.chat_message("user"):
            st.markdown(item["question"])
            st.caption(f"Роль: {item['role_label']}")
        with st.chat_message("assistant"):
            render_result(item["result"])

    question = st.chat_input("Питання про ліцензування, напр.: «На який строк видається ліцензія?»")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
        st.caption(f"Роль: {label}")

    api_key = ui.get_api_key(st.secrets)
    with st.chat_message("assistant"):
        if not api_key:
            st.error("Не налаштовано ключ ANTHROPIC_API_KEY: додайте його у файл .env (локально) або в Secrets застосунку.")
            return
        with st.spinner("Шукаю в актах і перевіряю цитати…"):
            result = rag.answer(
                question,
                options[label],
                client=load_llm_client(api_key),
                index_client=load_index(),
                embed_model=load_embed_model(),
            )
        render_result(result)
    history.append({"question": question, "role_label": label, "result": result})


main()
