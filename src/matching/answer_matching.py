# src/evaluation/answer_matching.py

import re
import os
import sys

# --- Filet de secours externe : grader de Qwen2.5-Math ---------------------
# Code tiers, vendu localement dans qwen_grader/ (voir README du projet pour
# la commande de telechargement). N'est utilise qu'en DERNIER recours, apres
# que notre propre logique interne a echoue -- jamais a la place.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "qwen_grader"))
try:
    from grader import math_equal as _qwen_math_equal
    QWEN_GRADER_AVAILABLE = True
except ImportError:
    QWEN_GRADER_AVAILABLE = False


def _try_qwen_grader(pred, ref):
    """Ne doit jamais faire planter answers_match, meme si le grader externe
    leve une exception inattendue."""
    if not QWEN_GRADER_AVAILABLE:
        return False
    try:
        return bool(_qwen_math_equal(str(pred), str(ref), timeout=True))
    except Exception as e:
        print(f"    [answer_matching] qwen_grader a leve une exception "
              f"({type(e).__name__}), traite comme non concluant.")
        return False


# --- Extraction de la reponse finale (inchangee depuis l'Architecture 1) ---

# Mots qui ne comptent pas comme "prose" : fonctions et constantes usuelles
# pouvant legitimement apparaitre dans une reponse mathematique courte.
_MATH_WORDS = {
    "sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh",
    "arcsin", "arccos", "arctan", "log", "exp", "sqrt", "det", "min",
    "max", "lim", "mod", "gcd", "lcm", "abs", "pi", "inf", "infty",
}


def _looks_like_prose(line):
    """
    True si la ligne ressemble a une phrase ou a un intitule d'etape plutot
    qu'a une reponse (ex: 'Step 7: Combine x and y to find z'). Utilise
    uniquement par le dernier repli d'extraction : un chiffre dans la ligne
    ne suffit pas a en faire une reponse.
    """
    if re.match(r'^\s*(step|plan|etape|\u00e9tape)\b', line, re.IGNORECASE):
        return True
    if re.match(r'^\s*\d+\s*[\.\)]\s', line):  # item numerote "7. ..."
        return True
    no_latex = re.sub(r'\\[a-zA-Z]+', ' ', line)
    words = [w for w in re.findall(r'[A-Za-z]{3,}', no_latex)
             if w.lower() not in _MATH_WORDS]
    return len(words) > 3



def extract_final_answer_with_source(text):
    """
    Comme extract_final_answer, mais retourne aussi la provenance :
    'marker' (#### ou \\boxed{} trouve), 'sentence_fallback' (phrase de
    conclusion), 'last_line' (repli precedent), ou None si rien trouve.
    """
    if text is None:
        return None, None

    matches = list(re.finditer(r'####\s*(.+)', text))
    for m in reversed(matches):
        candidate = m.group(1).strip().split('\n')[0].strip()

        candidate = re.sub(r'^####\s*', '', candidate).strip()

        if '<number>' in candidate or '<reponse>' in candidate:
            continue

        cut_match = re.search(r'\.\s+[A-Z]', candidate)
        if cut_match:
            candidate = candidate[:cut_match.start() + 1].strip()

        if candidate.endswith(':') and not re.search(r'[\d\\]', candidate):
            continue

        if candidate:
            return candidate, "marker"

    start = text.rfind(r'\boxed{')
    if start != -1:
        start += len(r'\boxed{')
        depth = 1
        end = start
        while end < len(text) and depth > 0:
            if text[end] == '{':
                depth += 1
            elif text[end] == '}':
                depth -= 1
            end += 1
        if depth == 0:
            return text[start:end - 1].strip(), "marker"

    tail = re.split(r'(?<=[.!?])\s+', text.strip())[-3:]
    for sentence in reversed(tail):
        m = re.search(
            r'(?:answer|result|total|sum|value|need to collect|put in)'
            r'(?:[^.\d]{0,40})?(?:is|are|of)?\s*'
            r'(?:approximately\s*)?([\-]?\d[\d,]*\.?\d*)',
            sentence, re.IGNORECASE,
        )
        if m:
            value = m.group(1).replace(',', '')
            return value, "sentence_fallback"

    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    if lines:
        last_line = lines[-1].rstrip('.')
        if (len(last_line) < 80 and '.' not in last_line.rstrip('.')
                and re.search(r'\d', last_line)
                and not _looks_like_prose(last_line)):
            return last_line, "last_line"

    return None, None


def extract_final_answer(text):
    """Compatibilite : ne retourne que la valeur, sans la provenance."""
    value, _ = extract_final_answer_with_source(text)
    return value


def clean_expression(text):
    """
    Nettoie une expression avant comparaison : retire les enrobages
    (delimiteurs \\(\\) \\[\\] $, puis \\boxed{} residuel/imbrique),
    les unites textuelles, et gere les parentheses englobantes de
    facon equilibree (sans casser un appel de fonction type sqrt(x)).
    """
    if text is None:
        return None

    text = text.strip()

    for _ in range(3):
        match = re.match(r'^\\boxed\{(.*)\}$', text.strip())
        if match:
            text = match.group(1).strip()
        else:
            break

    text = text.replace(r"\(", "").replace(r"\)", "")
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = text.replace("$", "")

    text = re.sub(r'\\text\{[^{}]*\}(\^?\d*)?', '', text)
    text = text.replace(r"^\circ", "").replace("^{\\circ}", "")
    text = text.replace("{,}", "")

    text = text.replace(r"\left(", "(").replace(r"\right)", ")")
    text = text.replace(r"\left[", "[").replace(r"\right]", "]")

    stripped = text.strip()
    if stripped.startswith('(') and stripped.endswith(')'):
        depth = 0
        wraps_all = True
        has_top_level_comma = False
        for i, ch in enumerate(stripped):
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0 and i != len(stripped) - 1:
                    wraps_all = False
                    break
            elif ch == ',' and depth == 1:
                has_top_level_comma = True
        if wraps_all and not has_top_level_comma:
            text = stripped[1:-1].strip()

    text = text.replace(" ", "")

    return text


def _single_equiv(a, b):
    """Compare deux valeurs individuelles (composantes d'une paire)."""
    return answers_match(a, b)


def _internal_match(predicted, reference):
    """Notre logique de comparaison existante (cascade : egalite textuelle,
    numerique, paires ordonnees, puis equivalence symbolique via SymPy)."""
    if predicted is None or reference is None:
        return False

    pred = clean_expression(str(predicted))
    ref = clean_expression(str(reference))

    if pred == ref:
        return True

    pred_tuple_match = re.match(r'^\(([^,()]+),([^,()]+)\)$', pred.replace(" ", ""))
    ref_tuple_match = re.match(r'^\(([^,()]+),([^,()]+)\)$', ref.replace(" ", ""))
    if pred_tuple_match and ref_tuple_match:
        p1, p2 = pred_tuple_match.groups()
        r1, r2 = ref_tuple_match.groups()
        if _single_equiv(p1, r1) and _single_equiv(p2, r2):
            return True

    try:
        if abs(float(pred) - float(ref)) < 1e-9:
            return True
    except (TypeError, ValueError):
        pass

    try:
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations,
            implicit_multiplication_application,
        )
        transformations = standard_transformations + (implicit_multiplication_application,)

        def to_sympy_syntax(s):
            s = re.sub(r'\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}', r'(\1)/(\2)', s)
            s = re.sub(r'\\[dt]?frac(\d)(\d)', r'(\1)/(\2)', s)
            s = s.replace(r'\pi', 'pi')
            s = re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', s)
            s = re.sub(r'(?<=[0-9a-zA-Z)])sqrt\(', r'*sqrt(', s)
            s = s.replace('^', '**')
            return s

        s1 = parse_expr(to_sympy_syntax(pred), transformations=transformations)
        s2 = parse_expr(to_sympy_syntax(ref), transformations=transformations)
        from sympy import simplify
        if simplify(s1 - s2) == 0:
            return True
    except Exception:
        pass

    return pred.lower() == ref.lower()


def answers_match_with_source(predicted, reference):
    """
    Version tracee de answers_match : retourne (bool, source), avec
    source in {'internal', 'qwen_grader', None}. Le grader de Qwen2.5-Math
    n'est consulte QUE si notre propre logique a echoue.
    """
    if predicted is None or reference is None:
        return False, None

    if _internal_match(predicted, reference):
        return True, "internal"

    if _try_qwen_grader(predicted, reference):
        return True, "qwen_grader"

    return False, None


def answers_match(predicted, reference):
    """Compatibilite : ne retourne que le booleen (comportement inchange
    pour tout le code qui appelait deja cette fonction)."""
    matched, _ = answers_match_with_source(predicted, reference)
    return matched