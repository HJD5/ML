from pathlib import Path
import json
import altair as alt
import pandas as pd
import streamlit as st
from model import fit, METHODS
from semantic import available

AVAILABLE_METHODS = [method for method in METHODS if method != 'semantic' or available()]

st.set_page_config(page_title='Ғылыми жарияланымдарды топтастыру', page_icon='📚', layout='wide')
st.title('Ғылыми жарияланымдарды топтастыру')
st.caption('2.0 · Модельдерді салыстыру · Нақты деректер · Жаңа мақаланы тексеру')
st.write('Мақалалардың атаулары мен аңдатпаларын жүктеңіз. Модель ұқсас мәтіндерді топтастырып, әр топтың негізгі сөздерін көрсетеді.')
st.caption('Мәтіндер қазақ, орыс немесе ағылшын тілінде болуы мүмкін. Әртүрлі тілдегі тақырыптас мақалалар бөлек топтарға түсуі мүмкін: TF-IDF сөздердің сәйкестігін пайдаланады.')

COLUMN_LABELS = {'title': 'Мақала атауы', 'abstract': 'Аңдатпа', 'reference_topic': 'Салыстыруға арналған бағыт', 'source': 'Дереккөз', 'authors': 'Авторлар', 'year': 'Жыл', 'license': 'Лицензия', 'cluster': 'Топ', 'keywords': 'Негізгі сөздер', 'count': 'Мақала саны', 'representative': 'Топқа тән мақала', 'k': 'Топ саны', 'silhouette_cosine': 'Silhouette (косинустық)'}
COLUMN_LABELS.update({'similarity': 'Косинустық ұқсастық', 'smallest_group': 'Ең кіші топ', 'largest_group': 'Ең үлкен топ',
                      'method': 'Модель', 'mode': 'Топ санын таңдау', 'clusters': 'Топ саны',
                      'train_ari': 'Оқыту деректеріндегі ARI', 'holdout_ari': 'Бөлек деректердегі ARI',
                      'adjusted_rand_index': 'ARI', 'train_articles': 'Оқыту мақалалары', 'holdout_articles': 'Тексеру мақалалары',
                      'holdout_without_features': 'Белгілері жоқ мәтіндер', 'train_silhouette': 'Оқыту Silhouette'})

def display_table(table):
    table = table.copy()
    if 'method' in table:
        table['method'] = table['method'].map(lambda value: METHODS.get(value, value))
    if 'mode' in table:
        table['mode'] = table['mode'].replace({'auto': 'Автоматты', 'fixed': '5 топ'})
    return table.rename(columns=COLUMN_LABELS)

with st.sidebar:
    st.header('Деректер мен баптаулар')
    dataset = st.selectbox('Дайын деректер', ['100 нақты мақала · RuSciBench', '40 жасанды оқу мысалы'])
    uploaded = st.file_uploader('UTF-8 форматындағы CSV: title, abstract', type=['csv'])
    method = st.selectbox('Модель', AVAILABLE_METHODS, format_func=lambda value: METHODS[value])
    st.caption('Лемматизация орыс сөздерінің тұлғаларын біріктіреді. LSA мәтіндік белгілердің өлшемін азайтады. Таңбалық модель сөз бөліктерін салыстырады.')
    automatic = st.checkbox('Топ санын автоматты таңдау (2–8)', value=True)
    k = None if automatic else int(st.number_input('Топ саны', min_value=2, max_value=20, value=5))
    run = st.button('Мақалаларды топтастыру', type='primary', width='stretch')
    st.caption('Әр мәтін бір топқа жатады. Топ саны зерттеу бағыттарының нақты санына әрқашан сәйкес келе бермейді. Бағыттар саны белгілі болса, оны қолмен көрсетіңіз.')

try:
    builtin = 'real_100_ru.csv' if dataset.startswith('100') else 'demo_ru.csv'
    source = uploaded if uploaded is not None else Path(__file__).parent / 'data' / builtin
    frame = pd.read_csv(source, sep=None, engine='python', encoding='utf-8-sig')
except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
    st.error(f'CSV файлын оқу мүмкін болмады: {exc}')
    st.stop()

if uploaded is None:
    if builtin == 'real_100_ru.csv':
        st.info('RuSciBench: орыс тіліндегі 100 нақты мақала, 5 бағыт бойынша 20 мақаладан. Бағыт белгілері тек бағалау үшін қолданылады.')
        st.markdown('[Деректер көзі — RuSciBench](https://huggingface.co/datasets/mlsa-iai-msu-lab/ru_sci_bench_mteb)')
    else:
        st.info('Жасанды оқу деректері: орыс тіліндегі 40 аңдатпа. Бұлар нақты жарияланымдар емес. Мұндағы жоғары метрикалар нақты ғылыми мәтіндердегі сапаны дәлелдемейді.')
else:
    st.caption(f'Жүктелген файл: {uploaded.name}. Дайын деректердің орнына осы файл қолданылады.')
with st.expander(f'Бастапқы деректер: {len(frame)} жол', expanded=False):
    st.dataframe(display_table(frame), hide_index=True, width='stretch')

signature = (uploaded.getvalue() if uploaded else builtin, k, method, 'v2')
if run:
    try:
        with st.spinner('Модельді оқыту және бағалау…'):
            st.session_state['result'] = fit(frame, k, method)
            st.session_state['signature'] = signature
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

result = st.session_state.get('result')
if result is None:
    st.write('Модельді іске қосу үшін «Мақалаларды топтастыру» батырмасын басыңыз.')
    st.stop()
if st.session_state.get('signature') != signature:
    st.warning('Деректер немесе баптаулар өзгерді. Қайта есептеу үшін «Мақалаларды топтастыру» батырмасын басыңыз.')
    st.stop()

a, b, c = st.columns(3)
a.metric('Мақала саны', result.metrics['articles'])
b.metric('Топ саны', result.metrics['clusters'])
c.metric('Silhouette (косинустық)', f"{result.metrics['silhouette_cosine']:.3f}")
st.caption('Silhouette көрсеткіші −1 мен 1 аралығында болады және TF-IDF кеңістігіндегі топтардың бөлінуін бағалайды. Ол ғылыми бағытты анықтау дәлдігі емес. Автоматты таңдау ағымдағы деректерде осы көрсеткішті барынша арттырады.')
if result.metrics['silhouette_cosine'] < .05:
    st.warning('Топтар әлсіз бөлінген. Негізгі сөздер мен мысалдарды қарап, басқа модельді немесе топ санын тексеріңіз. 0,05 — бағдарлау үшін алынған шек, сапа кепілдігі емес.')
if result.metrics['removed_rows']:
    st.warning(f"Жойылған бос және қайталанатын жолдар: {result.metrics['removed_rows']}")
if 'adjusted_rand_index' in result.metrics:
    st.write(f"reference_topic белгілерімен салыстырғандағы ARI: **{result.metrics['adjusted_rand_index']:.3f}**. Бұл баған модельді оқытуда қолданылмайды.")

overview, articles, inference, evaluation = st.tabs(['Топтар', 'Мақалалар және экспорт', 'Жаңа мақала', 'Модельді бағалау'])
with overview:
    st.dataframe(display_table(result.groups), hide_index=True, width='stretch')
    chart = alt.Chart(result.points).mark_circle(size=100).encode(
        x=alt.X('x:Q', title='SVD 1'), y=alt.Y('y:Q', title='SVD 2'),
        color=alt.Color('cluster:N', title='Топ'), tooltip=[alt.Tooltip('title:N', title='Мақала атауы'), alt.Tooltip('cluster:N', title='Топ')]).interactive()
    st.altair_chart(chart, width='stretch')
    st.caption('SVD екіөлшемді проекциясы жуық көрініс береді: суреттегі нүктелердің арақашықтығы бұрмалануы мүмкін.')
with articles:
    selected = st.selectbox('Топты көрсету', ['Барлығы'] + result.groups.cluster.tolist())
    table = result.data if selected == 'Барлығы' else result.data.loc[result.data.cluster.eq(selected)]
    query = st.text_input('Атауы немесе аңдатпасы бойынша іздеу')
    if query.strip():
        table = table.loc[(table.title+' '+table.abstract).str.contains(query.strip(), case=False, regex=False)]
    st.caption(f'Көрсетілген мақалалар: {len(table)}')
    st.dataframe(display_table(table), hide_index=True, width='stretch')
    st.download_button('Барлық нәтижені CSV форматында жүктеп алу', result.data.to_csv(index=False).encode('utf-8-sig'),
                       'clustered_articles.csv', 'text/csv')
    st.download_button('Топтардың сипаттамасын жүктеу', result.groups.to_csv(index=False).encode('utf-8-sig'), 'groups.csv', 'text/csv')
    st.download_button('Метрикаларды жүктеу', json.dumps(result.metrics, ensure_ascii=False, indent=2), 'metrics.json', 'application/json')
with inference:
    with st.form('article'):
        title = st.text_input('Мақала атауы')
        abstract = st.text_area('Аңдатпа')
        submit = st.form_submit_button('Тобын анықтау')
    if submit:
        try:
            group, keywords, similarity = result.assign(title, abstract)
            st.success(f'Топ {group}: {keywords}')
            st.write(f'Топ орталығына косинустық ұқсастық: {similarity:.3f}. Бұл дұрыс жауаптың ықтималдығы емес.')
            st.write('Мазмұны ең ұқсас үш мақала:')
            st.dataframe(display_table(result.neighbors(title, abstract)), hide_index=True, width='stretch')
        except ValueError as exc:
            st.warning(str(exc))
with evaluation:
    st.subheader('Топ санын таңдау')
    st.dataframe(display_table(result.scores), hide_index=True)
    st.bar_chart(result.groups.set_index('cluster')['count'])
    st.write('Жобаны қорғау үшін нақты аңдатпалар жинап, сарапшы белгілеген бағыттармен ARI арқылы салыстырыңыз. Бірнеше іске қосу нәтижесін тексеріп, пәнаралық мақалалардағы қателерді бөлек талдаңыз.')
    st.subheader('Ағымдағы деректерде модельдерді салыстыру')
    st.caption('Бұл салыстыруда модельдер осы деректерде оқытылады және бағаланады. Белгілер кеңістігі әртүрлі болғандықтан, Silhouette мәндерін модельдер арасында тікелей сапа рейтингі ретінде қолданбаңыз.')
    if st.button('Модельдерді салыстыру', key='compare_models'):
        with st.spinner('Модельдер салыстырылуда…'):
            comparisons = []
            for candidate in AVAILABLE_METHODS:
                try:
                    fitted = fit(frame, k, candidate)
                    comparisons.append({key: fitted.metrics[key] for key in ['method', 'clusters', 'silhouette_cosine', 'adjusted_rand_index'] if key in fitted.metrics})
                except ValueError as exc:
                    st.warning(f'{METHODS[candidate]}: {exc}')
            st.session_state['comparison'] = (signature, pd.DataFrame(comparisons))
    compared = st.session_state.get('comparison')
    if compared is not None and compared[0] == signature:
        st.dataframe(display_table(compared[1]), hide_index=True, width='stretch')
        st.download_button('Салыстыру нәтижесін жүктеу', compared[1].to_csv(index=False).encode('utf-8-sig'), 'model_comparison.csv', 'text/csv')
    benchmark = Path(__file__).parent/'benchmark'/'comparison_v3.csv'
    if benchmark.exists():
        with st.expander('Бөлек 100 мақалада орындалған тексеру'):
            st.write('Барлық модель 100 мақалада оқытылды. Одан кейін басқа 100 мақаланың тобы қайта оқытусыз анықталды. Мақала идентификаторлары мен мәтіндері қайталанбайды. Баптаулар бөлек деректердегі бағалауға дейін бекітілді.')
            st.dataframe(display_table(pd.read_csv(benchmark)), hide_index=True, width='stretch')
            st.caption('Бұл — бір ғана бөлу нәтижесі. ARI ғылыми бағыт белгілерімен сәйкестікті бағалайды; пайыздық дәлдік емес. Қазақша және ағылшынша мәтіндердегі сапа бөлек тексерілген жоқ.')
