"""Streamlit demo: Indonesian political hoax detection from text, OCR and image.

Run from the repository root:  streamlit run app/app.py
"""
import json
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from evaluation import (FINAL, MODELS, SPEC, evaluasi, fetch_assets, hoax_probability, load_all, read_csv)
from flow import flow
from strings import T

HERE = Path(__file__).resolve().parent
SAMPLES = json.loads((HERE / 'samples' / 'samples.json').read_text(encoding='utf-8'))
NAMES = {'U-T1': 'BiLSTM', 'U-T2': 'IndoBERT', 'U-I1': 'ResNet-18', 'U-I2': 'EfficientNet-B0', 'DL-B1': 'BiLSTM + ResNet-18',
         'DL-B2': 'IndoBERT + ResNet-18', 'DL-B3': 'IndoBERT + EfficientNet-B0'}
GROUPS = {'text': ['U-T1', 'U-T2'], 'image': ['U-I1', 'U-I2'], 
          'both': [k for k in SPEC if k.startswith('R2_title_body')], 'short': [k for k in SPEC if k.startswith('R2_title_OCR')]}

# Every real article in the training data has body text, so the final model reads a missing body as a
# hoax signal. Posts without body text are scored by the variant that was trained without it.
NO_BODY = 'R2_title_OCR/DL-B2'

st.set_page_config(page_title='Indonesian Political Hoax Check', page_icon='🔎', layout='wide')
st.html(f"<style>{(HERE / 'style.css').read_text(encoding='utf-8')}</style>")

start = 'id' if st.query_params.get('lang') == 'id' else 'en'
hero = st.container(key='hero')
_, corner = hero.columns([2.4, 1])
lang = corner.segmented_control('Language', ['en', 'id'], default=start, key='lang', label_visibility='collapsed',
                                format_func={'en': 'English', 'id': 'Indonesia'}.get) or start
st.query_params['lang'] = lang
t = T[lang]


def num(value, digits=3):
    text = f'{value:.{digits}f}'
    return text.replace('.', ',') if lang == 'id' else text


def pct(value):
    """Never show 0% or 100%: the model is not certain of anything."""
    if value > .99: return '>99%'
    return '<1%' if value < .01 else f'{value:.0%}'


def model_name(key, grouped=False):
    name = NAMES[key.split('/')[-1]]
    if key == FINAL: return f"{name} ({t['final']})"
    return f"{name}, {t['without']}" if key.startswith('R2_title_OCR') and not grouped else name


@st.cache_resource(show_spinner=False)
def assets():
    error = fetch_assets()
    if error: raise RuntimeError(error)      # raised, so a failed download is not cached
    return True


@st.cache_resource(show_spinner=False, max_entries=1)
def pipeline():
    from pipeline import Pipeline
    return Pipeline()


def diagram(step=None, seen=None, score=None):
    """The flow diagram, with the values found so far written in the boxes. Shown with st.markdown,
    because st.html removes SVG."""
    seen, v = seen or {}, {}
    if 'size' in seen: v['post'] = '{} × {} px'.format(*seen['size'])
    if 'sharpness' in seen: v['ocr'] = t['v_words'].format(len(seen['ocr'].split())) if seen['sharpness'] >= 30 else t['v_skip']
    if 'terms' in seen: v['topic'] = t['v_no'] if step == 'stopped' else t['v_yes']
    if 'cosine' in seen: v['match'] = f"CLIP {num(seen['cosine'])}"
    if score is not None: v['score'] = pct(score)
    return flow(t['flow'], step, v, '' if score is None else 'hoax' if score >= .5 else 'real')


def summary(vector, bins=24):
    """Average size of the feature values in equal slices, scaled to 0-1."""
    parts = np.array([np.abs(c).mean() for c in np.array_split(np.asarray(vector).ravel(), bins)])
    return (parts / parts.max()).round(3).tolist()


def cropped(image, crop):
    """crop: left, right, top, bottom in percent. A strip thinner than 10% is taken as a slip and ignored."""
    left, right, top, bottom = crop
    if crop == (0, 100, 0, 100) or right - left < 10 or bottom - top < 10: return image
    w, h = image.size
    return image.crop((w * left // 100, h * top // 100, max(w * right // 100, 1), max(h * bottom // 100, 1)))


def analyse(raw, title, body, crop, label, step):
    from pipeline import NotPolitical, highlight, open_rgb
    image = cropped(open_rgb(BytesIO(raw)), crop)
    try:
        x = pipeline().run(image, title, body, step, politics_only=True)
    except NotPolitical as stop:
        x = stop.args[0]
    marked = highlight(image, x['boxes'])
    marked.thumbnail((1000, 1000))
    out = {k: x.get(k) for k in ('size', 'sharpness', 'ocr', 'words', 'terms')} | dict(marked=marked, title=title, body=body, label=label)
    if 'bank' not in x: return out | dict(scores=None)
    _, _, _, vocab, nets = load_all()
    scores = {k: float(hoax_probability(k, None, x['bank'], x['clip'], vocab, nets[k], rows=[0])[0]) for k in SPEC}
    has_body = bool(body.strip())
    shown = GROUPS['text'] + GROUPS['image'] + GROUPS['both'] if has_body else GROUPS['image'] + GROUPS['short']
    scores = {k: scores[k] for k in shown}
    return out | dict(scores=scores, used=FINAL if has_body else NO_BODY, cosine=x['cosine'],
                      bars=dict(text=summary(x['bank']['clean_ocr' if has_body else 'title_ocr']), image=summary(x['bank']['resnet18_cropped'])))


def strip(rows_of, ends, mid, keys_shown=tuple(SPEC), used=FINAL, plain=False):
    html = f'<div class="strip" style="--mid:{mid}%"><div class="ends"><span></span><span><span>{ends[0]}</span><span>{ends[1]}</span></span><span></span></div>'
    for group, keys in GROUPS.items():
        keys = [k for k in keys if k in keys_shown]
        if not keys: continue
        html += f"<h4>{t['groups'][group]}</h4>"
        for k in keys:
            mark, value = rows_of(k)
            html += (f'<div class="row{" final" if k == used else ""}"><span>{escape(NAMES[k.split("/")[-1]] if plain else model_name(k, grouped=True))}</span>'
                     f'<span class="track">{mark}</span><span class="val">{value}</span></div>')
    return html + '</div>'


def dots(scores, used, keys):
    def row(k):
        v = scores[k]
        return f'<i class="{"h" if v >= .5 else "r"}" style="left:{v * 100:.1f}%"></i>', escape(pct(v))
    return strip(row, t['axis'], 50, keys, used, plain=True)


def explain(r):
    """The same steps as the diagram, in words and with the values of this post."""
    sharp = f"{r['sharpness']:.0f}"
    steps = [('ocr', t['ex_read'], t['s_read'].format(sharp=sharp, n=len(r['ocr'].split())) if r['sharpness'] >= 30 else t['s_blur'].format(sharp=sharp)),
             ('topic', t['ex_topic'], t['s_topic'].format(terms=escape(', '.join(r['terms'][:6]))) if r['scores'] else t['s_topic_no'])]
    if r['scores']:
        alone = dict(i=pct(r['scores']['U-I1']), b=pct(r['scores']['U-T2']) if 'U-T2' in r['scores'] else '')
        bars = ''.join(f'<span class="bars {k}">' + ''.join(f'<i style="height:{v * 100:.0f}%"></i>' for v in r['bars'][k]) + '</span>' for k in ('text', 'image'))
        steps += [('match', t['ex_match'], t['s_match'].format(cos=num(r['cosine']), level=t['match_low'] if r['cosine'] < .18 else t['match_ok'])),
                  ('text', t['ex_num'], t['s_num'].format(n=r['words']) + bars),
                  (f"score {'hoax' if r['scores'][r['used']] >= .5 else 'real'}", t['ex_score'], escape(t['s_score'].format(p=pct(r['scores'][r['used']])) + ' ' + t['s_both' if alone['b'] else 's_image'].format(**alone)))]
    return '<ol class="steps">' + ''.join(f'<li class="{k}"><b>{h}</b><span>{text}</span></li>' for k, h, text in steps) + '</ol>'


def show_result(r):
    left, right = st.columns([1, 1.15], gap='large')
    if r['scores'] is None:
        left.html(f'<div class="answer off"><p class="verdict">{t["off"]}</p><p>{t["off_note"]}</p></div>')
    else:
        p = r['scores'][r['used']]
        kind = 'hoax' if p >= .5 else 'real'
        votes = sum(v >= .5 for v in r['scores'].values())
        left.html(f'<div class="answer {kind}"><p class="verdict">{t[kind]}</p><p class="big">{escape(pct(p))}</p><p>{t["score"]}. {t["of"].format(votes, len(r["scores"]))}</p>'
                  f'<p class="human">{t["human"]}</p></div>')
        if r['label'] and r['label'] != kind: left.html(f"<p class='missed'>{t['missed_' + r['label']]}</p>")
        if r['used'] == NO_BODY: left.html(f"<p class='quiet'>{t['no_body']}</p>")
        elif len(r['body'].split()) < 80: left.html(f"<p class='quiet'>{t['short_note']}</p>")
        with left:
            st.subheader(t['all_models'], anchor=False)
            st.html(f"<p class='quiet'>{t['all_note']}</p>" + dots(r['scores'], r['used'], r['scores']))
    with right:
        st.subheader(t['how'] if r['scores'] else t['how_stop'], anchor=False)
        st.html(explain(r))
    st.subheader(t['saw'], anchor=False)
    a, b = st.columns([1, 1.15], gap='large')
    a.image(r['marked'], width='stretch')
    with b:
        st.html(f"<p class='quiet'>{t['saw_note']}</p>")
        st.markdown(f"**{t['headline']}**")
        st.text(r['title'])
        if r['body'].strip():
            st.markdown(f"**{t['body'].split(' (')[0]}**")
            st.text(r['body'][:600] + ('…' if len(r['body']) > 600 else ''))
        st.markdown(f"**{t['ocr']}**")
        st.text(t['skipped'] if r['sharpness'] < 30 else r['ocr'] or t['none'])


@st.cache_data
def thumbnail(name):
    from PIL import Image, ImageOps
    with Image.open(HERE / 'samples' / name) as im:
        return ImageOps.fit(im.convert('RGB'), (600, 400), centering=(.5, .05))


def example_input():
    chosen = None
    for i, (column, label, sample) in enumerate(zip(st.columns(4), t['ex'], SAMPLES)):
        column.image(thumbnail(sample['image']), width='stretch')
        source = escape(sample['source'])
        if sample['url']: source = f'<a href="{escape(sample["url"])}" target="_blank" rel="noopener">{source}</a>'
        column.html(f'<p class="origin {sample["label"]}">{t["from_checked" if sample.get("checked") else "from_" + sample["label"]].format(source)}</p>')
        if column.button(label, key=f'ex{i}', width='stretch'): chosen = SAMPLES[i]
    st.html(f"<p class='quiet'>{t['examples_note']}</p>")
    if chosen is None: return False, None
    return True, ((HERE / 'samples' / chosen['image']).read_bytes(), chosen['title'], chosen['body'], (0, 100, 0, 100), chosen['label'])


def own_input():
    left, right = st.columns([1, 1.15], gap='large')
    with left:
        upload = st.file_uploader(t['image'], type=['jpg', 'jpeg', 'png', 'webp'])
        st.html(f"<p class='quiet'>{t['limits']}</p>")
        with st.expander(t['crop']):
            x = st.slider(t['crop_x'], 0, 100, (0, 100), 1)
            y = st.slider(t['crop_y'], 0, 100, (0, 100), 1)
            if upload is not None:
                from pipeline import open_rgb
                try: st.image(cropped(open_rgb(upload), (*x, *y)), width=260)
                except (OSError, ValueError): st.write(t['bad_image'])
    with right:
        title = st.text_input(t['headline'], placeholder=t['headline_ph'], max_chars=300)
        body = st.text_area(t['body'], placeholder=t['body_ph'], max_chars=20000, height=140)
        go = st.button(t['check'], type='primary', width='stretch')
    if go and (upload is None or not title.strip()):
        st.warning(t['need'])
        return False, None
    return go, (upload.getvalue(), title, body, (*x, *y), None) if go else None


def check_tab():
    mode = st.segmented_control(t['mode'][0], [0, 1], default=0, format_func=t['mode'].__getitem__, label_visibility='collapsed', key='mode') or 0
    go, post = example_input() if mode == 0 else own_input()
    picture = st.empty()
    if go:
        st.session_state.pop('result', None)
        note = st.empty()
        def step(name, seen):
            picture.markdown(diagram(name, seen), unsafe_allow_html=True)
            note.html(f"<p class='now' role='status'>{t['steps'][name]}</p>")
        try:
            note.html(f"<p class='now' role='status'>{t['working']}</p>")
            picture.markdown(diagram('ocr'), unsafe_allow_html=True)
            st.session_state.result = analyse(*post, step) | dict(mode=mode)
            message = None
        except Exception as error:
            if str(error) == 'too_large': message = t['too_large']
            elif type(error).__name__ in ('UnidentifiedImageError', 'DecompressionBombError'): message = t['bad_image']
            else:
                print('check failed:', repr(error), flush=True)
                message = t['failed']
        note.empty()
        if message:
            picture.markdown(diagram(), unsafe_allow_html=True)
            st.error(message)
            return
    r = st.session_state.get('result')
    if r is None or r['mode'] != mode: picture.markdown(diagram(), unsafe_allow_html=True)
    else:
        picture.markdown(diagram('done' if r['scores'] else 'stopped', r, r['scores'] and r['scores'][r['used']]), unsafe_allow_html=True)
        show_result(r)
    st.subheader(t['rel'], anchor=False)
    st.html('<div class="trust">' + ''.join(f'<div><b>{a}</b><span>{b}</span></div>' for a, b in t['rel_items']) + '</div>')


def cm_table(caption, cm):
    h, r = t['lh'], t['lr']
    return (f"<table class='cm'><caption>{caption}</caption><tr><th></th><th>{t['pred']}: {h}</th><th>{t['pred']}: {r}</th></tr>"
            f"<tr><th>{t['actual']}: {h}</th><td class='ok'>{cm[0, 0]}</td><td class='bad'>{cm[0, 1]}</td></tr>"
            f"<tr><th>{t['actual']}: {r}</th><td class='bad'>{cm[1, 0]}</td><td class='ok'>{cm[1, 1]}</td></tr></table>")


def compare_tab(table, pred, elig, y):
    st.subheader(t['cmp_h'])
    st.html(f"<p class='lead'>{t['cmp_note']}</p>")
    rows, low = table.set_index('key'), .75
    place = lambda v: (max(v, low) - low) / (1 - low) * 100
    def row(k):
        r = rows.loc[k]
        a, b = place(r['CI 2,5%']), place(r['CI 97,5%'])
        return f'<b style="left:{a:.1f}%;width:{b - a:.1f}%"></b><i class="n" style="left:{place(r["Macro-F1"]):.1f}%"></i>', num(r['Macro-F1'])
    st.html(strip(row, [num(low, 2), num(1, 2)], place(rows.loc[FINAL, 'Macro-F1'])))
    st.html(f"<p class='lead'>{t['finding']}</p>")
    with st.expander(t['table']):
        full = pd.DataFrame({t['pick']: [model_name(k) for k in rows.index], t['f1']: rows['Macro-F1'].values,
                             '95% CI': [f"{num(a)}–{num(b)}" for a, b in zip(rows['CI 2,5%'], rows['CI 97,5%'])],
                             t['rh']: rows['Recall hoaks'].values, t['rr']: rows['Recall real'].values,
                             t['miss']: rows['Hoaks terlewat'].values, t['alarm']: rows['Alarm palsu'].values,
                             'McNemar p': ['–' if np.isnan(p) else '<0.001' if p < .001 else num(p) for p in rows['McNemar p vs final']]})
        st.dataframe(full.style.format({c: num for c in (t['f1'], t['rh'], t['rr'])}), hide_index=True, width='stretch')
    st.subheader(t['cm'])
    key = st.selectbox(t['pick'], list(SPEC), index=list(SPEC).index(FINAL), format_func=model_name)
    test = read_csv(MODELS / ('unimodal/' + key if key.startswith('U-') else key) / 'test_predictions.csv')
    a, b = st.columns(2, gap='large')
    a.html(cm_table(t['cm_deploy'], confusion_matrix(y[elig], pred[key][elig], labels=[0, 1])))
    b.html(cm_table(t['cm_test'], confusion_matrix(test.label_id.astype(int), test.prediction_id.astype(int), labels=[0, 1])))


def browse_tab(prob, pred, elig, y):
    st.subheader(t['br_h'])
    st.html(f"<p class='lead'>{t['br_note']}</p>")
    rec, names = load_all()[0], np.array([t['lh'], t['lr']])
    frame = pd.DataFrame({t['c_id']: rec.id, t['c_title']: rec.title, t['c_label']: names[y],
                          t['c_pred']: names[pred[FINAL]], t['c_score']: prob[FINAL] * 100})
    pick = st.radio(t['show'], [0, 1, 2], format_func=t['show_o'].__getitem__, horizontal=True)
    right = pred[FINAL] == y
    keep = elig & (True if pick == 0 else ~right if pick == 1 else right)
    st.html(f"<p class='quiet'>{t['detail']}</p>")
    event = st.dataframe(frame[keep], hide_index=True, width='stretch', height=400, on_select='rerun', selection_mode='single-row',
                 column_config={t['c_score']: st.column_config.ProgressColumn(min_value=0, max_value=100, format='%.1f%%')})
    if event.selection.rows and event.selection.rows[0] < keep.sum():
        i = np.flatnonzero(keep)[event.selection.rows[0]]
        st.subheader(rec.title.iloc[i], anchor=False)
        st.html(f"<p class='lead'>{t['actual']}: <strong>{names[y[i]]}</strong></p>" + dots({k: prob[k][i] for k in SPEC}, FINAL, tuple(SPEC)))


hero.title(t['title'], anchor=False)
hero.html(f"<p class='lead'>{t['lead']}</p>")
try:
    with st.spinner(t['loading']):
        assets()
        TABLE, PROB, PRED, ELIG, Y = evaluasi()
except RuntimeError as error:
    print('assets failed:', repr(error), flush=True)
    st.error(t['assets'])
    st.stop()

tab_check, tab_compare, tab_browse, tab_about = st.tabs(t['tabs'])
with tab_check: check_tab()
with tab_compare: compare_tab(TABLE, PRED, ELIG, Y)
with tab_browse: browse_tab(PROB, PRED, ELIG, Y)
with tab_about: st.markdown(t['about'])
