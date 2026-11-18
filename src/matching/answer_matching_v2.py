# src/evaluation/answer_matching_v2.py
#
# Version 2 de la comparaison de reponses. PRINCIPE : v2 est un SUR-ENSEMBLE de v1.
# Toute paire acceptee par v1 (logique interne, sans grader externe) reste acceptee ;
# v2 n'ajoute que des regles supplementaires, chacune documentee et testee.
# Le grader externe de Qwen n'est JAMAIS utilise ici.
#
# Depend de answer_matching.py (v1, inchange, sha256 7583ccee...).

import re
import signal
import random
import warnings
from contextlib import contextmanager

from answer_matching import (
    _internal_match as _v1_match,
    extract_final_answer_with_source as _v1_extract,
    clean_expression,
)

VERSION = "v2.0"


# ---------------------------------------------------------------------------
# Extraction : \boxed{ non ferme
# ---------------------------------------------------------------------------

def _recover_unclosed_boxed(text):
    """Le modele oublie parfois l'accolade fermante : '\\boxed{\\frac{a}{b}$.'.
    On recupere le reste de la ligne si ses propres accolades sont equilibrees."""
    start = text.rfind(r'\boxed{')
    if start == -1:
        return None
    start += len(r'\boxed{')
    depth = 1
    k = start
    while k < len(text) and depth > 0:
        depth += (text[k] == '{') - (text[k] == '}')
        k += 1
    if depth == 0:
        return None                       # bloc ferme : v1 sait deja le lire
    rest = text[start:].split('\n')[0]
    rest = rest.rstrip().rstrip('$').rstrip().rstrip('.').rstrip().rstrip('$').strip()
    if not rest:
        return None
    d = 0
    for ch in rest:
        d += (ch == '{') - (ch == '}')
        if d < 0:
            return None
    return rest if d == 0 else None


def extract_final_answer_with_source(text):
    val, src = _v1_extract(text)
    if text is not None and src in (None, 'sentence_fallback', 'last_line'):
        rec = _recover_unclosed_boxed(text)
        if rec:
            return rec, 'marker_recovered'
    return val, src


# ---------------------------------------------------------------------------
# Normalisation LaTeX
# ---------------------------------------------------------------------------

_VAR_PREFIX = re.compile(r'^\s*([A-Za-z](?:\([A-Za-z]\))?)\s*=\s*(?!=)')


def _norm_latex(s):
    s = str(s).strip()
    s = s.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac')
    s = re.sub(r'\\(left|right)\b', '', s)
    s = re.sub(r'\\[,;:! ]', '', s)
    s = s.replace(r'\%', '').replace('%', '')
    s = s.replace('$', '')
    s = s.replace(r'\cdot', '*').replace(r'\times', '*')
    s = re.sub(r'\s+', ' ', s).strip().rstrip('.').strip()
    return s


def _strip_var(s):
    m = _VAR_PREFIX.match(s)
    return (m.group(1), s[m.end():].strip()) if m else (None, s)


# ---------------------------------------------------------------------------
# LaTeX -> sympy (accolades imbriquees)
# ---------------------------------------------------------------------------

def _group(s, i):
    """s[i] == '{' : retourne (contenu, indice apres l'accolade fermante)."""
    depth = 0
    for k in range(i, len(s)):
        if s[k] == '{':
            depth += 1
        elif s[k] == '}':
            depth -= 1
            if depth == 0:
                return s[i + 1:k], k + 1
    raise ValueError("accolades non equilibrees")


def _latex_to_py(s):
    out = []
    i = 0
    while i < len(s):
        if s.startswith(r'\frac', i):
            j = i + 5
            while j < len(s) and s[j] == ' ':
                j += 1
            if j < len(s) and s[j] == '{':
                a, j = _group(s, j)
            else:
                a, j = s[j], j + 1
            while j < len(s) and s[j] == ' ':
                j += 1
            if j < len(s) and s[j] == '{':
                b, j = _group(s, j)
            else:
                b, j = s[j], j + 1
            out.append('((%s)/(%s))' % (_latex_to_py(a), _latex_to_py(b)))
            i = j
        elif s.startswith(r'\sqrt', i):
            j = i + 5
            n = None
            if j < len(s) and s[j] == '[':
                k = s.index(']', j)
                n = s[j + 1:k]
                j = k + 1
            if j < len(s) and s[j] == '{':
                a, j = _group(s, j)
            else:
                raise ValueError("sqrt sans accolade")
            if n is None:
                out.append('sqrt(%s)' % _latex_to_py(a))
            else:
                out.append('((%s)**(1/(%s)))' % (_latex_to_py(a), _latex_to_py(n)))
            i = j
        elif s[i] == '^' and i + 1 < len(s) and s[i + 1] == '{':
            a, j = _group(s, i + 1)
            out.append('**(%s)' % _latex_to_py(a))
            i = j
        elif s[i] == '_' and i + 1 < len(s) and s[i + 1] == '{':
            a, j = _group(s, i + 1)
            out.append('_' + re.sub(r'\W', '', a))
            i = j
        elif s[i] == '{':
            a, j = _group(s, i)
            out.append('(%s)' % _latex_to_py(a))
            i = j
        elif s[i] == '\\':
            m = re.match(r'\\([A-Za-z]+)', s[i:])
            if not m:
                raise ValueError("macro inconnue")
            name = m.group(1)
            table = {'pi': 'pi', 'infty': 'oo', 'sin': 'sin', 'cos': 'cos', 'tan': 'tan', 'cot': 'cot',
                     'sec': 'sec', 'csc': 'csc', 'ln': 'log', 'log': 'log', 'exp': 'exp',
                     'arcsin': 'asin', 'arccos': 'acos', 'arctan': 'atan'}
            if name not in table:
                raise ValueError("macro non geree : " + name)
            out.append(table[name] + ' ')
            i += len(m.group(0))
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)


class _Timeout(Exception):
    pass


@contextmanager
def _time_limit(seconds):
    def handler(signum, frame):
        raise _Timeout()
    try:
        old = signal.signal(signal.SIGALRM, handler)
        signal.alarm(seconds)
        armed = True
    except (ValueError, AttributeError):          # pas le thread principal / pas de SIGALRM
        armed = False
    try:
        yield
    finally:
        if armed:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


def _to_sympy(s):
    from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                            implicit_multiplication_application, convert_xor)
    import sympy
    s = _norm_latex(s)
    s = re.sub(r'\b[cC]_?\{?(\d)\}?', r'c\1', s)            # constantes d'integration C_1, c_{1}
    s = _latex_to_py(s)
    s = re.sub(r'\be\s*\*\*', 'E**', s)                      # e^x  ->  exp(x)
    s = re.sub(r'(?<![A-Za-z])i(?![A-Za-z(])', 'I', s)       # i imaginaire isole
    s = s.replace('^', '**')
    tr = standard_transformations + (implicit_multiplication_application, convert_xor)
    local = {'E': sympy.E, 'I': sympy.I, 'pi': sympy.pi, 'oo': sympy.oo}
    return parse_expr(s, transformations=tr, local_dict=local, evaluate=True)


def _sympy_equal(a, b):
    import sympy
    try:
        with _time_limit(4), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ea, eb = _to_sympy(a), _to_sympy(b)
            sa, sb = ea.free_symbols, eb.free_symbols
            if {str(x) for x in sa} != {str(x) for x in sb}:
                return False
            diff = ea - eb
            if not sa:
                return abs(complex(sympy.N(diff))) < 1e-9
            if sympy.simplify(diff) == 0:
                return True
            rnd = random.Random(12345)
            good = 0
            for _ in range(6):
                sub = {x: sympy.Rational(rnd.randint(11, 97), rnd.randint(7, 31)) for x in sa}
                try:
                    va = complex(sympy.N(ea.subs(sub)))
                    vb = complex(sympy.N(eb.subs(sub)))
                except Exception:
                    continue
                if abs(va - vb) > 1e-8 * max(1.0, abs(va)):
                    return False
                good += 1
            return good >= 3
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Regles v2
# ---------------------------------------------------------------------------

def _split_top(s, sep=','):
    parts, depth, cur = [], 0, ''
    for ch in s:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(cur.strip())
            cur = ''
        else:
            cur += ch
    parts.append(cur.strip())
    return parts


def _core_match(p, r):
    """Egalite d'une valeur : v1 puis equivalence symbolique robuste."""
    if _v1_match(p, r):
        return True
    return _sympy_equal(p, r)


def _is_prose(s):
    words = re.findall(r'[A-Za-z]{3,}', re.sub(r'\\[a-zA-Z]+', ' ', s))
    return len(words) >= 2


def _numbers(s):
    return re.findall(r'-?\d+(?:\.\d+)?', s)


def answers_match_v2(predicted, reference):
    """Retourne (bool, source) ; source in {'v1', 'v2:<regle>', None}."""
    if predicted is None or reference is None:
        return False, None
    if _v1_match(predicted, reference):
        return True, 'v1'

    p0, r0 = _norm_latex(predicted), _norm_latex(reference)
    if not p0 or not r0:
        return False, None

    # R1 : prefixe de variable ('y=', 'x=') d'un seul cote, ou meme variable des deux cotes
    pv, pb = _strip_var(p0)
    rv, rb = _strip_var(r0)
    if (pv or rv) and (pv is None or rv is None or pv == rv):
        if pb and rb and (pb != p0 or rb != r0) and _core_match(pb, rb):
            return True, 'v2:variable_prefix'
    else:
        pb, rb = p0, r0

    # R2 : reference de la forme  a ≈ b  /  a \approx b  (+ unite)
    if r'\approx' in rb or '≈' in rb:
        for part in re.split(r'\\approx|≈', rb):
            part = re.sub(r'\\text\{[^{}]*\}', '', part)
            part = re.sub(r'(?<=[\d}])\s*[A-Za-z][A-Za-z ]*$', '', part).strip()
            if part and _core_match(pb, part):
                return True, 'v2:approx_reference'

    # R3 : listes  '[2, 3]'  contre  '2, 3'  (ordre respecte, longueur egale)
    def as_list(s):
        t = s.strip()
        if len(t) >= 2 and t[0] == '[' and t[-1] == ']':
            t = t[1:-1]
        elif len(t) >= 2 and t[0] == '{' and t[-1] == '}':
            t = t[1:-1]
        return _split_top(t)
    la, lb = as_list(pb), as_list(rb)
    if len(la) >= 2 and len(la) == len(lb):          # un tuple '(a,b)' reste un seul element : jamais pris pour une liste
        if all(_core_match(x, y) for x, y in zip(la, lb)):
            return True, 'v2:list'

    # R4 : equivalence symbolique robuste (accolades imbriquees, constantes C_1/c_1, e^x, cos x ...)
    if _sympy_equal(pb, rb):
        return True, 'v2:sympy'

    # R5 : reference en prose contenant un seul nombre ('The 60th caller.'), reponse = ce nombre
    if _is_prose(rb) and not re.search(r'[\\^_{}=]', rb):
        nums = _numbers(rb)
        if len(nums) == 1:
            try:
                if abs(float(pb.replace(',', '')) - float(nums[0])) < 1e-9:
                    return True, 'v2:prose_number'
            except ValueError:
                pass

    return False, None


def answers_match(predicted, reference):
    return answers_match_v2(predicted, reference)[0]
