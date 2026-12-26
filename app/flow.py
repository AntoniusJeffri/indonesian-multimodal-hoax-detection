"""The animated diagram of the pipeline: one post goes in, three signals are read, one score comes out.
While a post is checked, each box lights up as its step runs and then shows the value it produced."""
from html import escape

# name: wide (x, y, width), phone (x, y, width)
NODES = {'post': ((0, 120, 176), (92, 0, 176)), 'ocr': ((248, 120, 176), (92, 116, 176)), 'topic': ((496, 120, 176), (92, 232, 176)),
         'image': ((760, 0, 196), (0, 368, 112)), 'match': ((760, 120, 196), (124, 368, 112)), 'text': ((760, 240, 196), (248, 368, 112)),
         'score': ((1044, 120, 156), (92, 504, 176))}
EDGES = [('post', 'ocr'), ('ocr', 'topic'), ('topic', 'image'), ('topic', 'match'), ('topic', 'text'),
         ('image', 'score'), ('match', 'score'), ('text', 'score')]
# Boxes that are busy in each step of Pipeline.run, in the order the steps happen.
STEPS = [('ocr', ['post', 'ocr']), ('topic', ['topic']), ('clip', ['match']), ('bert', ['text']), ('score', ['image', 'score'])]
HEIGHT, HEAD = 84, 13


def states(step):
    """step: None (explainer), a step name, 'done' or 'stopped' (the post is not about politics)."""
    if step in (None, 'done'): return dict.fromkeys(NODES, 'on')
    if step == 'stopped': return {n: {'post': 'on', 'ocr': 'on', 'topic': 'stop'}.get(n, 'off') for n in NODES}
    now = [name for name, _ in STEPS].index(step)
    return {n: next('on' if i < now else 'busy' if i == now else 'off' for i, (_, group) in enumerate(STEPS) if n in group) for n in NODES}


def _draw(phone, state, words, values, verdict):
    at = {n: p[phone] for n, p in NODES.items()}
    out = ''
    for a, b in EDGES:
        (ax, ay, aw), (bx, by, bw) = at[a], at[b]
        if phone:
            x1, y1, x2, y2 = ax + aw / 2, ay + HEIGHT, bx + bw / 2, by - HEAD
            path = f'M{x1} {y1}C{x1} {(y1 + y2) / 2} {x2} {(y1 + y2) / 2} {x2} {y2}'
            head = f'{x2 - 8},{y2 - 1} {x2 + 8},{y2 - 1} {x2},{by - 1}'
        else:
            x1, y1, x2, y2 = ax + aw, ay + HEIGHT / 2, bx - HEAD, by + HEIGHT / 2
            path = f'M{x1} {y1}C{(x1 + x2) / 2} {y1} {(x1 + x2) / 2} {y2} {x2} {y2}'
            head = f'{x2 - 1},{y2 - 8} {x2 - 1},{y2 + 8} {bx - 1},{y2}'
        live = state[a] != 'off' and state[a] != 'stop' and state[b] != 'off'
        out += f'<path class="wire" d="{path}"></path>'
        if live: out += f'<path class="run" d="{path}"></path>'
        out += f'<polygon class="{"tip live" if live else "tip"}" points="{head}"></polygon>'
    for n, (x, y, w) in at.items():
        title, note = words[n]
        if state[n] != 'off': note = values.get(n, note)
        kind = f'{n} {verdict}' if n == 'score' and verdict else n
        out += (f'<g class="node {kind} {state[n]}"><rect x="{x}" y="{y}" width="{w}" height="{HEIGHT}" rx="14"></rect>'
                f'<text class="name" x="{x + w / 2}" y="{y + 36}">{escape(title)}</text>'
                f'<text class="note" x="{x + w / 2}" y="{y + 61}">{escape(str(note))}</text></g>')
    box = '-6 -6 372 600' if phone else '-6 -6 1212 336'
    return f'<svg class="{"phone" if phone else "wide"}" viewBox="{box}" role="img" aria-label="{escape(words["label"])}">{out}</svg>'


def flow(words, step=None, values=None, verdict=''):
    state, values = states(step), values or {}
    return f'<div class="flow">{_draw(0, state, words, values, verdict)}{_draw(1, state, words, values, verdict)}</div>'
